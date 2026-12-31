// Progressive path tracer for Rayforge (wgpu)
// Tuned for older hardware (Intel HD Graphics 4600 / Haswell)

struct CameraUniform {
    lookfrom: vec3<f32>,
    pad0: f32,
    lookat: vec3<f32>,
    pad1: f32,
    vup: vec3<f32>,
    vfov: f32,
    pixel_delta_u: vec3<f32>,
    pad2: f32,
    pixel_delta_v: vec3<f32>,
    pad3: f32,
    top_left_pixel: vec3<f32>,
    pad4: f32,
    defocus_disk_u: vec3<f32>,
    defocus_angle: f32,
    defocus_disk_v: vec3<f32>,
    focus_dist: f32,
    image_width: u32,
    image_height: u32,
    samples_per_pixel: u32,
    max_depth: u32,
    frame_index: u32,
    pad5: u32,
    pad6: u32,
    pad7: u32,
}

struct Sphere {
    center: vec3<f32>,
    radius: f32,
    mat_type: u32,
    albedo: vec3<f32>,
    fuzz_or_ior: f32,
}

struct Ray {
    origin: vec3<f32>,
    direction: vec3<f32>,
}

struct HitRecord {
    position: vec3<f32>,
    normal: vec3<f32>,
    distance: f32,
    front_face: bool,
    mat_type: u32,
    albedo: vec3<f32>,
    fuzz_or_ior: f32,
}

struct ScatterRecord {
    attenuation: vec3<f32>,
    scattered: Ray,
    absorbed: bool,
}

// Ping-pong: read from accum_in, write to accum_out.
@group(0) @binding(0)
var<uniform> camera: CameraUniform;
@group(0) @binding(1)
var<storage, read> spheres: array<Sphere>;
@group(0) @binding(2)
var accum_in: texture_2d<f32>;
@group(0) @binding(3)
var accum_out: texture_storage_2d<rgba16float, write>;

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) global_invocation_id: vec3<u32>) {
    let x = global_invocation_id.x;
    let y = global_invocation_id.y;

    if x >= camera.image_width || y >= camera.image_height {
        return;
    }

    var seed = x + y * camera.image_width + camera.frame_index * 1973u;
    seed = pcg_hash(seed);

    var pixel_color = vec3<f32>(0.0, 0.0, 0.0);

    for(var s = 0u; s < camera.samples_per_pixel; s++) {
        let ray = get_ray(f32(x), f32(y), &seed);
        pixel_color += ray_color(ray, camera.max_depth, &seed);
    }

    pixel_color /= f32(camera.samples_per_pixel);

    // Ping-pong accumulation: read previous frame from accum_in,
    // write the updated running average to accum_out.
    // Note: textureLoad for texture_2d requires the mip level (0) as the 3rd argument.
    let prev = textureLoad(accum_in, vec2<i32>(i32(x), i32(y)), 0);
    let frame = f32(camera.frame_index);
    let blended = (prev.rgb * frame + pixel_color) / (frame + 1.0);

    textureStore(accum_out, vec2<i32>(i32(x), i32(y)), vec4<f32>(blended, 1.0));
}

fn scatter(ray_in: Ray, hit_record: HitRecord, seed: ptr<function, u32>) -> ScatterRecord {
    var result: ScatterRecord;
    result.absorbed = false;

    if hit_record.mat_type == 0u {
        var dir = hit_record.normal + rand_in_unit_sphere(seed);
        if dot(dir, dir) < 1e-16 {
            dir = hit_record.normal;
        }
        result.scattered = Ray(hit_record.position, dir);
        result.attenuation = hit_record.albedo;
    } else if hit_record.mat_type == 1u {
        let reflected = reflect(normalize(ray_in.direction), hit_record.normal)
            + hit_record.fuzz_or_ior * rand_in_unit_sphere(seed);
        if dot(reflected, hit_record.normal) <= 0.0 {
            result.absorbed = true;
            return result;
        }
        result.scattered = Ray(hit_record.position, reflected);
        result.attenuation = hit_record.albedo;
    } else {
        let ri = select(
                hit_record.fuzz_or_ior,
                1.0 / hit_record.fuzz_or_ior,
                hit_record.front_face,
            );
        let unit_dir = normalize(ray_in.direction);
        let cos_theta = min(dot(-unit_dir, hit_record.normal), 1.0);
        let sin_theta = sqrt(1.0 - cos_theta * cos_theta);

        let cannot_refract = ri * sin_theta > 1.0;
        var direction: vec3<f32>;
        if cannot_refract || reflectance(cos_theta, ri) > rand_f32(seed) {
            direction = reflect(unit_dir, hit_record.normal);
        } else {
            direction = refract(unit_dir, hit_record.normal, ri);
        }
        result.scattered = Ray(hit_record.position, direction);
        result.attenuation = vec3<f32>(1.0, 1.0, 1.0);
    }

    return result;
}

fn ray_color(ray: Ray, max_depth: u32, seed: ptr<function, u32>) -> vec3<f32> {
    var current_ray = ray;
    var attenuation = vec3<f32>(1.0, 1.0, 1.0);
    var color = vec3<f32>(0.0, 0.0, 0.0);

    for(var depth = 0u; depth < max_depth; depth++) {
        let hit_record = hit_world(current_ray, 0.001, 1e30);

        if hit_record.distance < 0.0 {
            let unit_dir = normalize(current_ray.direction);
            let a = 0.5 * (unit_dir.y + 1.0);
            let bg = (1.0 - a) * vec3<f32>(1.0, 1.0, 1.0) + a * vec3<f32>(0.5, 0.7, 1.0);

            color = attenuation * bg;

            break;
        }

        let scatter_record = scatter(current_ray, hit_record, seed);
        if scatter_record.absorbed {
            color = vec3<f32>(0.0, 0.0, 0.0);
            break;
        }

        attenuation *= scatter_record.attenuation;
        current_ray = scatter_record.scattered;
    }

    return color;
}

fn get_ray(pixel_x: f32, pixel_y: f32, seed: ptr<function, u32>) -> Ray {
    let ox = rand_f32(seed) - 0.5;
    let oy = rand_f32(seed) - 0.5;

    let pixel_sample = camera.top_left_pixel + (pixel_x + ox) * camera.pixel_delta_u
        + (pixel_y + oy) * camera.pixel_delta_v;

    var origin = camera.lookfrom;
    if camera.defocus_angle > 0.0 {
        let p = rand_in_unit_disk(seed);
        origin = camera.lookfrom + p.x * camera.defocus_disk_u + p.y * camera.defocus_disk_v;
    }

    return Ray(origin, pixel_sample - origin);
}

fn reflect(v: vec3<f32>, n: vec3<f32>) -> vec3<f32> {
    return v - 2.0 * dot(v, n) * n;
}

fn refract(uv: vec3<f32>, n: vec3<f32>, etai_over_etat: f32) -> vec3<f32> {
    let cos_theta = min(dot(-uv, n), 1.0);
    let ray_out_perp = etai_over_etat * (uv + cos_theta * n);
    let ray_out_parallel = -sqrt(abs(1.0 - dot(ray_out_perp, ray_out_perp))) * n;

    return ray_out_perp + ray_out_parallel;
}

fn reflectance(cosine: f32, ref_idx: f32) -> f32 {
    var r0 = (1.0 - ref_idx) / (1.0 + ref_idx);
    r0 = r0 * r0;

    return r0 + (1.0 - r0) * pow(1.0 - cosine, 5.0);
}

fn pcg_hash(input: u32) -> u32 {
    var state = input * 747796405u + 2891336453u;
    var word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;

    return (word >> 22u) ^ word;
}

fn rand_f32(seed: ptr<function, u32>) -> f32 {
    *seed = pcg_hash(*seed);

    return f32(*seed) / 4294967295.0;
}

fn rand_in_unit_sphere(seed: ptr<function, u32>) -> vec3<f32> {
    var position: vec3<f32>;

    loop {
        position = vec3<f32>(
                rand_f32(seed) * 2.0 - 1.0,
                rand_f32(seed) * 2.0 - 1.0,
                rand_f32(seed) * 2.0 - 1.0,
            );
        let lensq = dot(position, position);
        if lensq < 1.0 && lensq > 1e-32 {
            break;
        }
    }

    return position / sqrt(dot(position, position));
}

fn rand_in_unit_disk(seed: ptr<function, u32>) -> vec3<f32> {
    var position: vec3<f32>;

    loop {
        position = vec3<f32>(rand_f32(seed) * 2.0 - 1.0, rand_f32(seed) * 2.0 - 1.0, 0.0);
        let lensq = dot(position, position);
        if lensq < 1.0 && lensq > 1e-32 {
            break;
        }
    }

    return position;
}

fn ray_at(ray: Ray, distance: f32) -> vec3<f32> {
    return ray.origin + distance * ray.direction;
}

fn set_face_normal(ray: Ray, outward_normal: vec3<f32>) -> vec3<f32> {
    let front = dot(ray.direction, outward_normal) < 0.0;
    if front {
        return outward_normal;
    }

    return -outward_normal;
}

fn hit_sphere(sphere: Sphere, ray: Ray, distance_min: f32, distance_max: f32) -> HitRecord {
    var hit_record: HitRecord;
    hit_record.distance = -1.0;

    let oc = sphere.center - ray.origin;
    let a = dot(ray.direction, ray.direction);
    let half_b = dot(ray.direction, oc);
    let c = dot(oc, oc) - sphere.radius * sphere.radius;
    let discriminant = half_b * half_b - a * c;

    if discriminant < 0.0 {
        return hit_record;
    }

    let sqrtd = sqrt(discriminant);
    var root = (half_b - sqrtd) / a;
    if root <= distance_min || root >= distance_max {
        root = (half_b + sqrtd) / a;
        if root <= distance_min || root >= distance_max {
            return hit_record;
        }
    }

    hit_record.distance = root;
    hit_record.position = ray_at(ray, root);
    let outward = (hit_record.position - sphere.center) / sphere.radius;
    hit_record.normal = set_face_normal(ray, outward);
    hit_record.front_face = dot(ray.direction, outward) < 0.0;
    hit_record.mat_type = sphere.mat_type;
    hit_record.albedo = sphere.albedo;
    hit_record.fuzz_or_ior = sphere.fuzz_or_ior;

    return hit_record;
}

fn hit_world(ray: Ray, distance_min: f32, distance_max: f32) -> HitRecord {
    var closest: HitRecord;
    closest.distance = distance_max;
    var hit_anything = false;

    let count = arrayLength(&spheres);
    for(var i = 0u; i < count; i++) {
        let hit_record = hit_sphere(spheres[i], ray, distance_min, closest.distance);
        if hit_record.distance > 0.0 {
            hit_anything = true;
            closest = hit_record;
        }
    }

    if !hit_anything {
        closest.distance = -1.0;
    }

    return closest;
}
