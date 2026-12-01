// Progressive path tracer for Rayforge (wgpu)
// Tuned for older hardware (Intel HD Graphics 4600 / Haswell)

struct CameraUniform {
    lookfrom: vec3<f32>,
    _pad0: f32,
    lookat: vec3<f32>,
    _pad1: f32,
    vup: vec3<f32>,
    vfov: f32,
    pixel_delta_u: vec3<f32>,
    _pad2: f32,
    pixel_delta_v: vec3<f32>,
    _pad3: f32,
    top_left_pixel: vec3<f32>,
    _pad4: f32,
    defocus_disk_u: vec3<f32>,
    defocus_angle: f32,
    defocus_disk_v: vec3<f32>,
    focus_dist: f32,
    image_width: u32,
    image_height: u32,
    samples_per_pixel: u32,
    max_depth: u32,
    frame_index: u32,
    _pad5: u32,
    _pad6: u32,
    _pad7: u32,
}

struct Sphere {
    center: vec3<f32>,
    radius: f32,
    mat_type: u32,
    albedo: vec3<f32>,
    fuzz_or_ior: f32,
}

struct HitRecord {
    p: vec3<f32>,
    normal: vec3<f32>,
    t: f32,
    front_face: bool,
    mat_type: u32,
    albedo: vec3<f32>,
    fuzz_or_ior: f32,
}

struct Ray {
    origin: vec3<f32>,
    direction: vec3<f32>,
}

struct ScatterResult {
    attenuation: vec3<f32>,
    scattered: Ray,
    absorbed: bool,
}

// Ping-pong: read from accum_in, write to accum_out.
@group(0) @binding(0) var<uniform> camera: CameraUniform;
@group(0) @binding(1) var<storage, read> spheres: array<Sphere>;
@group(0) @binding(2) var accum_in: texture_2d<f32>;
@group(0) @binding(3) var accum_out: texture_storage_2d<rgba16float, write>;

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let x = gid.x;
    let y = gid.y;

    if (x >= camera.image_width || y >= camera.image_height) {
        return;
    }

    var seed = x + y * camera.image_width + camera.frame_index * 1973u;
    seed = pcg_hash(seed);

    var pixel_color = vec3<f32>(0.0, 0.0, 0.0);

    for (var s = 0u; s < camera.samples_per_pixel; s++) {
        let r = get_ray(f32(x), f32(y), &seed);
        pixel_color += ray_color(r, camera.max_depth, &seed);
    }

    pixel_color /= f32(camera.samples_per_pixel);

    // Ping-pong accumulation: read previous frame from accum_in,
    // write the updated running average to accum_out.
    // Note: textureLoad for texture_2d requires the mip level (0) as the 3rd argument.
    let prev  = textureLoad(accum_in, vec2<i32>(i32(x), i32(y)), 0);
    let frame = f32(camera.frame_index);
    let blended = (prev.rgb * frame + pixel_color) / (frame + 1.0);

    textureStore(accum_out, vec2<i32>(i32(x), i32(y)), vec4<f32>(blended, 1.0));
}

fn scatter(r_in: Ray, rec: HitRecord, seed: ptr<function, u32>) -> ScatterResult {
    var result: ScatterResult;
    result.absorbed = false;

    if (rec.mat_type == 0u) {
        var dir = rec.normal + rand_in_unit_sphere(seed);
        if (dot(dir, dir) < 1e-16) {
            dir = rec.normal;
        }
        result.scattered = Ray(rec.p, dir);
        result.attenuation = rec.albedo;
    } else if (rec.mat_type == 1u) {
        let reflected = reflect(normalize(r_in.direction), rec.normal)
                      + rec.fuzz_or_ior * rand_in_unit_sphere(seed);
        if (dot(reflected, rec.normal) <= 0.0) {
            result.absorbed = true;
            return result;
        }
        result.scattered = Ray(rec.p, reflected);
        result.attenuation = rec.albedo;
    } else {
        let ri = select(rec.fuzz_or_ior, 1.0 / rec.fuzz_or_ior, rec.front_face);
        let unit_dir = normalize(r_in.direction);
        let cos_theta = min(dot(-unit_dir, rec.normal), 1.0);
        let sin_theta = sqrt(1.0 - cos_theta * cos_theta);

        let cannot_refract = ri * sin_theta > 1.0;
        var direction: vec3<f32>;
        if (cannot_refract || reflectance(cos_theta, ri) > rand_f32(seed)) {
            direction = reflect(unit_dir, rec.normal);
        } else {
            direction = refract(unit_dir, rec.normal, ri);
        }
        result.scattered = Ray(rec.p, direction);
        result.attenuation = vec3<f32>(1.0, 1.0, 1.0);
    }
    return result;
}

fn ray_color(r: Ray, max_depth: u32, seed: ptr<function, u32>) -> vec3<f32> {
    var current_ray = r;
    var attenuation = vec3<f32>(1.0, 1.0, 1.0);
    var color = vec3<f32>(0.0, 0.0, 0.0);

    for (var depth = 0u; depth < max_depth; depth++) {
        let rec = hit_world(current_ray, 0.001, 1e30);

        if (rec.t < 0.0) {
            let unit_dir = normalize(current_ray.direction);
            let a = 0.5 * (unit_dir.y + 1.0);
            let bg = (1.0 - a) * vec3<f32>(1.0, 1.0, 1.0) + a * vec3<f32>(0.5, 0.7, 1.0);
            color = attenuation * bg;
            break;
        }

        let sc = scatter(current_ray, rec, seed);
        if (sc.absorbed) {
            color = vec3<f32>(0.0, 0.0, 0.0);
            break;
        }

        attenuation *= sc.attenuation;
        current_ray = sc.scattered;
    }

    return color;
}

fn get_ray(pixel_x: f32, pixel_y: f32, seed: ptr<function, u32>) -> Ray {
    let ox = rand_f32(seed) - 0.5;
    let oy = rand_f32(seed) - 0.5;

    let pixel_sample = camera.top_left_pixel
                     + (pixel_x + ox) * camera.pixel_delta_u
                     + (pixel_y + oy) * camera.pixel_delta_v;

    var origin = camera.lookfrom;
    if (camera.defocus_angle > 0.0) {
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
    let r_out_perp = etai_over_etat * (uv + cos_theta * n);
    let r_out_parallel = -sqrt(abs(1.0 - dot(r_out_perp, r_out_perp))) * n;
    return r_out_perp + r_out_parallel;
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
    var p: vec3<f32>;
    loop {
        p = vec3<f32>(
            rand_f32(seed) * 2.0 - 1.0,
            rand_f32(seed) * 2.0 - 1.0,
            rand_f32(seed) * 2.0 - 1.0
        );
        let lensq = dot(p, p);
        if (lensq < 1.0 && lensq > 1e-32) {
            break;
        }
    }
    return p / sqrt(dot(p, p));
}

fn rand_in_unit_disk(seed: ptr<function, u32>) -> vec3<f32> {
    var p: vec3<f32>;
    loop {
        p = vec3<f32>(
            rand_f32(seed) * 2.0 - 1.0,
            rand_f32(seed) * 2.0 - 1.0,
            0.0
        );
        let lensq = dot(p, p);
        if (lensq < 1.0 && lensq > 1e-32) {
            break;
        }
    }
    return p;
}

fn ray_at(r: Ray, t: f32) -> vec3<f32> {
    return r.origin + t * r.direction;
}

fn set_face_normal(r: Ray, outward_normal: vec3<f32>) -> vec3<f32> {
    let front = dot(r.direction, outward_normal) < 0.0;
    if (front) {
        return outward_normal;
    }
    return -outward_normal;
}

fn hit_sphere(s: Sphere, r: Ray, t_min: f32, t_max: f32) -> HitRecord {
    var rec: HitRecord;
    rec.t = -1.0;

    let oc = s.center - r.origin;
    let a = dot(r.direction, r.direction);
    let half_b = dot(r.direction, oc);
    let c = dot(oc, oc) - s.radius * s.radius;
    let discriminant = half_b * half_b - a * c;

    if (discriminant < 0.0) {
        return rec;
    }

    let sqrtd = sqrt(discriminant);
    var root = (half_b - sqrtd) / a;
    if (root <= t_min || root >= t_max) {
        root = (half_b + sqrtd) / a;
        if (root <= t_min || root >= t_max) {
            return rec;
        }
    }

    rec.t = root;
    rec.p = ray_at(r, root);
    let outward = (rec.p - s.center) / s.radius;
    rec.normal = set_face_normal(r, outward);
    rec.front_face = dot(r.direction, outward) < 0.0;
    rec.mat_type = s.mat_type;
    rec.albedo = s.albedo;
    rec.fuzz_or_ior = s.fuzz_or_ior;
    return rec;
}

fn hit_world(r: Ray, t_min: f32, t_max: f32) -> HitRecord {
    var closest: HitRecord;
    closest.t = t_max;
    var hit_anything = false;

    let count = arrayLength(&spheres);
    for (var i = 0u; i < count; i++) {
        let rec = hit_sphere(spheres[i], r, t_min, closest.t);
        if (rec.t > 0.0) {
            hit_anything = true;
            closest = rec;
        }
    }

    if (!hit_anything) {
        closest.t = -1.0;
    }
    return closest;
}
