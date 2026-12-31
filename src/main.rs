//! Rayforge GPU — progressive path tracer using wgpu
//! Tries Vulkan first, falls back to OpenGL (GLES) backend.
//! Tuned for older hardware (Intel HD Graphics 4600 / Haswell).

use bytemuck::{bytes_of, cast_slice, Pod, Zeroable};
use pollster::block_on;
use std::{
    io::{self, Write},
    sync::Arc,
};
use wgpu::{
    util::{self, DeviceExt},
    Backends, BindGroup, BindGroupDescriptor, BindGroupEntry, BindGroupLayoutDescriptor,
    BindGroupLayoutEntry, BindingResource, BindingType, Buffer, BufferBindingType, BufferUsages,
    Color, ColorTargetState, ColorWrites, CommandEncoderDescriptor, ComputePassDescriptor,
    ComputePipeline, ComputePipelineDescriptor, CurrentSurfaceTexture, Device, DeviceDescriptor,
    ExperimentalFeatures, Extent3d, Features, FilterMode, FragmentState, Instance,
    InstanceDescriptor, InstanceFlags, Limits, LoadOp, MultisampleState, Operations,
    PipelineLayoutDescriptor, PowerPreference, PresentMode, PrimitiveState, PrimitiveTopology,
    Queue, RenderPassColorAttachment, RenderPassDescriptor, RenderPipeline,
    RenderPipelineDescriptor, RequestAdapterOptions, Sampler, SamplerBindingType,
    SamplerDescriptor, ShaderModuleDescriptor, ShaderSource, ShaderStages, StorageTextureAccess,
    StoreOp, Surface, SurfaceColorSpace, SurfaceConfiguration, Texture, TextureDescriptor,
    TextureDimension, TextureFormat, TextureSampleType, TextureUsages, TextureView,
    TextureViewDescriptor, TextureViewDimension, Trace, VertexState,
};
#[cfg(not(target_arch = "wasm32"))]
use winit::{
    application::ApplicationHandler,
    dpi::LogicalSize,
    event::WindowEvent,
    event_loop::{self, ActiveEventLoop, ControlFlow, EventLoop},
    keyboard::{KeyCode, PhysicalKey},
    window::{Window, WindowId},
};

// ---------------------------------------------------------------------------
// Uniforms / GPU data
// ---------------------------------------------------------------------------

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct CameraUniform {
    lookfrom: [f32; 3],
    pad0: f32,
    lookat: [f32; 3],
    pad1: f32,
    vup: [f32; 3],
    vfov: f32,
    pixel_delta_u: [f32; 3],
    pad2: f32,
    pixel_delta_v: [f32; 3],
    pad3: f32,
    top_left_pixel: [f32; 3],
    pad4: f32,
    defocus_disk_u: [f32; 3],
    defocus_angle: f32,
    defocus_disk_v: [f32; 3],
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

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GpuSphere {
    center: [f32; 3], // offset 0
    radius: f32,      // offset 12
    mat_type: u32,    // offset 16
    pad0: u32,        // offset 20 (WGSL alignment)
    pad1: u32,        // offset 24
    pad2: u32,        // offset 28
    albedo: [f32; 3], // offset 32
    fuzz_or_ior: f32, // offset 44
}

// ---------------------------------------------------------------------------
// Application state
// ---------------------------------------------------------------------------

struct App {
    window: Option<Arc<Window>>,
    device: Option<Device>,
    queue: Option<Queue>,
    surface: Option<Surface<'static>>,
    surface_config: Option<SurfaceConfiguration>,
    compute_pipeline: Option<ComputePipeline>,
    render_pipeline: Option<RenderPipeline>,
    camera_buffer: Option<Buffer>,
    sphere_buffer: Option<Buffer>,
    sampler: Option<Sampler>,

    // Ping-pong accumulation
    accum_texture_a: Option<Texture>,
    accum_texture_b: Option<Texture>,
    accum_view_a: Option<TextureView>,
    accum_view_b: Option<TextureView>,
    compute_bind_group_ab: Option<BindGroup>, // read A -> write B
    compute_bind_group_ba: Option<BindGroup>, // read B -> write A
    render_bind_group_a: Option<BindGroup>,   // display A
    render_bind_group_b: Option<BindGroup>,   // display B

    write_to_b: bool,

    width: u32,
    height: u32,
    frame_index: u32,
    samples_per_dispatch: u32,
    max_depth: u32,

    lookfrom: [f32; 3],
    lookat: [f32; 3],
    vup: [f32; 3],
    vfov: f32,
    defocus_angle: f32,
    focus_dist: f32,
}

impl App {
    fn init_wgpu(
        &mut self,
        window: Arc<Window>,
        #[cfg(not(target_arch = "wasm32"))] display_handle: event_loop::OwnedDisplayHandle,
    ) {
        let mut flags = InstanceFlags::from_env_or_default();
        flags |= InstanceFlags::ALLOW_UNDERLYING_NONCOMPLIANT_ADAPTER;

        let instance_descriptor = InstanceDescriptor {
            backends: Backends::VULKAN,
            flags,
            ..InstanceDescriptor::new_without_display_handle()
        };

        #[cfg(not(target_arch = "wasm32"))]
        let instance_descriptor = instance_descriptor.with_display_handle(Box::new(display_handle));
        let instance = Instance::new(instance_descriptor);
        let surface = instance
            .create_surface(window.clone())
            .expect("Failed to create surface");

        let adapter = block_on(instance.request_adapter(&RequestAdapterOptions {
            power_preference: PowerPreference::HighPerformance,
            compatible_surface: Some(&surface),
            force_fallback_adapter: false,
            apply_limit_buckets: false,
        }))
        .expect("No suitable GPU adapter found");

        let info = adapter.get_info();
        println!("{:#?}", info);
        println!("==== Adapter ====");
        println!("Name    : {}", info.name);
        println!("Backend : {:?}", info.backend);
        println!("Driver  : {}", info.driver);
        println!("Device  : {}", info.device);
        println!("=================");

        let adapter_features = adapter.features();
        let features =
            if adapter_features.contains(Features::TEXTURE_ADAPTER_SPECIFIC_FORMAT_FEATURES) {
                Features::TEXTURE_ADAPTER_SPECIFIC_FORMAT_FEATURES
            } else {
                Features::empty()
            };

        // wgpu 30: DeviceDescriptor has a new `experimental_features` field.
        let (device, queue) = block_on(adapter.request_device(&DeviceDescriptor {
            label: Some("Rayforge Device & Queue"),
            default_queue: Default::default(),
            required_features: features,
            required_limits: Limits::downlevel_defaults(),
            memory_hints: Default::default(),
            trace: Trace::Off,
            experimental_features: ExperimentalFeatures::default(),
        }))
        .expect("Failed to create device");

        let size = window.inner_size();
        self.width = size.width.max(1);
        self.height = size.height.max(1);

        let surface_capabilities = surface.get_capabilities(&adapter);
        let surface_format = surface_capabilities
            .formats
            .iter()
            .find(|f| f.has_srgb_suffix())
            .copied()
            .unwrap_or(surface_capabilities.formats[0]);

        // wgpu 30: SurfaceConfiguration has a new `color_space` field.
        let surface_config = SurfaceConfiguration {
            usage: TextureUsages::RENDER_ATTACHMENT,
            format: surface_format,
            width: self.width,
            height: self.height,
            present_mode: PresentMode::Fifo,
            alpha_mode: surface_capabilities.alpha_modes[0],
            view_formats: vec![],
            desired_maximum_frame_latency: 2,
            color_space: SurfaceColorSpace::Srgb,
        };
        surface.configure(&device, &surface_config);

        let accum_texture_a = create_accum_texture(&device, self.width, self.height);
        let accum_view_a = accum_texture_a.create_view(&Default::default());
        clear_accum_view(&device, &queue, &accum_view_a);

        let accum_texture_b = create_accum_texture(&device, self.width, self.height);
        let accum_view_b = accum_texture_b.create_view(&Default::default());
        clear_accum_view(&device, &queue, &accum_view_b);

        let camera_uniform = self.build_camera_uniform();
        let camera_buffer = device.create_buffer_init(&util::BufferInitDescriptor {
            label: Some("Camera Uniform Buffer"),
            contents: bytes_of(&camera_uniform),
            usage: BufferUsages::UNIFORM | BufferUsages::COPY_DST,
        });

        let spheres = Self::scene_spheres();
        let sphere_buffer = device.create_buffer_init(&util::BufferInitDescriptor {
            label: Some("Spheres Buffer"),
            contents: cast_slice(&spheres),
            usage: BufferUsages::STORAGE,
        });

        let compute_shader = device.create_shader_module(ShaderModuleDescriptor {
            label: Some("Compute Shader"),
            source: ShaderSource::Wgsl(include_str!("shaders/compute_shader.wgsl").into()),
        });

        let compute_bind_group_layout =
            device.create_bind_group_layout(&BindGroupLayoutDescriptor {
                label: Some("Compute Bind Group Layout"),
                entries: &[
                    BindGroupLayoutEntry {
                        binding: 0,
                        visibility: ShaderStages::COMPUTE,
                        ty: BindingType::Buffer {
                            ty: BufferBindingType::Uniform,
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    BindGroupLayoutEntry {
                        binding: 1,
                        visibility: ShaderStages::COMPUTE,
                        ty: BindingType::Buffer {
                            ty: BufferBindingType::Storage { read_only: true },
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    BindGroupLayoutEntry {
                        binding: 2,
                        visibility: ShaderStages::COMPUTE,
                        ty: BindingType::Texture {
                            sample_type: TextureSampleType::Float { filterable: false },
                            view_dimension: TextureViewDimension::D2,
                            multisampled: false,
                        },
                        count: None,
                    },
                    BindGroupLayoutEntry {
                        binding: 3,
                        visibility: ShaderStages::COMPUTE,
                        ty: BindingType::StorageTexture {
                            access: StorageTextureAccess::WriteOnly,
                            format: TextureFormat::Rgba16Float,
                            view_dimension: TextureViewDimension::D2,
                        },
                        count: None,
                    },
                ],
            });

        // wgpu 30: `bind_group_layouts` is now a slice of Option<&BindGroupLayout>,
        // and `push_constant_ranges` was replaced by `immediate_size: u32`.
        let compute_pipeline_layout = device.create_pipeline_layout(&PipelineLayoutDescriptor {
            label: Some("Compute Pipeline Layout"),
            bind_group_layouts: &[Some(&compute_bind_group_layout)],
            immediate_size: 0,
        });

        let compute_pipeline = device.create_compute_pipeline(&ComputePipelineDescriptor {
            label: Some("Compute Pipeline"),
            layout: Some(&compute_pipeline_layout),
            module: &compute_shader,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });

        let make_compute_bg = |input: &TextureView, output: &TextureView| {
            device.create_bind_group(&BindGroupDescriptor {
                label: Some("Compute Bind Group"),
                layout: &compute_bind_group_layout,
                entries: &[
                    BindGroupEntry {
                        binding: 0,
                        resource: camera_buffer.as_entire_binding(),
                    },
                    BindGroupEntry {
                        binding: 1,
                        resource: sphere_buffer.as_entire_binding(),
                    },
                    BindGroupEntry {
                        binding: 2,
                        resource: BindingResource::TextureView(input),
                    },
                    BindGroupEntry {
                        binding: 3,
                        resource: BindingResource::TextureView(output),
                    },
                ],
            })
        };
        let compute_bind_group_ab = make_compute_bg(&accum_view_a, &accum_view_b);
        let compute_bind_group_ba = make_compute_bg(&accum_view_b, &accum_view_a);

        let sampler = device.create_sampler(&SamplerDescriptor {
            label: Some("Display Sampler"),
            mag_filter: FilterMode::Linear,
            min_filter: FilterMode::Linear,
            ..Default::default()
        });

        let render_bind_group_layout =
            device.create_bind_group_layout(&BindGroupLayoutDescriptor {
                label: Some("Render Bind Group Layout"),
                entries: &[
                    BindGroupLayoutEntry {
                        binding: 0,
                        visibility: ShaderStages::FRAGMENT,
                        ty: BindingType::Texture {
                            sample_type: TextureSampleType::Float { filterable: true },
                            view_dimension: TextureViewDimension::D2,
                            multisampled: false,
                        },
                        count: None,
                    },
                    BindGroupLayoutEntry {
                        binding: 1,
                        visibility: ShaderStages::FRAGMENT,
                        ty: BindingType::Sampler(SamplerBindingType::Filtering),
                        count: None,
                    },
                ],
            });

        let render_pipeline_layout = device.create_pipeline_layout(&PipelineLayoutDescriptor {
            label: Some("Render Pipeline Layout"),
            bind_group_layouts: &[Some(&render_bind_group_layout)],
            immediate_size: 0,
        });

        let display_shader = device.create_shader_module(ShaderModuleDescriptor {
            label: Some("Display Shader"),
            source: ShaderSource::Wgsl(include_str!("shaders/display_shader.wgsl").into()),
        });

        // wgpu 30: `multiview` was renamed to `multiview_mask`.
        let render_pipeline = device.create_render_pipeline(&RenderPipelineDescriptor {
            label: Some("Display Pipeline"),
            layout: Some(&render_pipeline_layout),
            vertex: VertexState {
                module: &display_shader,
                entry_point: Some("vertex_shader_main"),
                buffers: &[],
                compilation_options: Default::default(),
            },
            fragment: Some(FragmentState {
                module: &display_shader,
                entry_point: Some("fragment_shader_main"),
                targets: &[Some(ColorTargetState {
                    format: surface_format,
                    blend: None,
                    write_mask: ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: PrimitiveState {
                topology: PrimitiveTopology::TriangleList,
                ..Default::default()
            },
            depth_stencil: None,
            multisample: MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        });

        let make_render_bg = |view: &TextureView| {
            device.create_bind_group(&BindGroupDescriptor {
                label: Some("Render Bind Group"),
                layout: &render_bind_group_layout,
                entries: &[
                    BindGroupEntry {
                        binding: 0,
                        resource: BindingResource::TextureView(view),
                    },
                    BindGroupEntry {
                        binding: 1,
                        resource: BindingResource::Sampler(&sampler),
                    },
                ],
            })
        };
        let render_bind_group_a = make_render_bg(&accum_view_a);
        let render_bind_group_b = make_render_bg(&accum_view_b);

        self.window = Some(window);
        self.device = Some(device);
        self.queue = Some(queue);
        self.surface = Some(surface);
        self.surface_config = Some(surface_config);
        self.compute_pipeline = Some(compute_pipeline);
        self.render_pipeline = Some(render_pipeline);
        self.camera_buffer = Some(camera_buffer);
        self.sphere_buffer = Some(sphere_buffer);
        self.sampler = Some(sampler);

        self.accum_texture_a = Some(accum_texture_a);
        self.accum_texture_b = Some(accum_texture_b);
        self.accum_view_a = Some(accum_view_a);
        self.accum_view_b = Some(accum_view_b);
        self.compute_bind_group_ab = Some(compute_bind_group_ab);
        self.compute_bind_group_ba = Some(compute_bind_group_ba);
        self.render_bind_group_a = Some(render_bind_group_a);
        self.render_bind_group_b = Some(render_bind_group_b);
        self.write_to_b = true;

        println!(
            "Rayforge GPU ready — {}×{}  (progressive, {} spp/frame, max_depth {})",
            self.width, self.height, self.samples_per_dispatch, self.max_depth
        );
        println!("");
        println!("Controls:");
        println!("  WASD        = move");
        println!("  Space/Shift = up/down");
        println!("  Arrows      = look");
        println!("  R           = reset");
        println!("  Esc / Q     = quit");
    }

    fn reset_accumulation(&mut self) {
        self.frame_index = 0;
        self.write_to_b = true;
        if let (Some(device), Some(queue), Some(va), Some(vb)) = (
            self.device.as_ref(),
            self.queue.as_ref(),
            self.accum_view_a.as_ref(),
            self.accum_view_b.as_ref(),
        ) {
            clear_accum_view(device, queue, va);
            clear_accum_view(device, queue, vb);
        }
    }

    fn build_camera_uniform(&self) -> CameraUniform {
        let aspect = self.width as f32 / self.height as f32;
        let theta = self.vfov.to_radians();
        let h = (theta / 2.0).tan();
        let viewport_height = 2.0 * h * self.focus_dist;
        let viewport_width = aspect * viewport_height;

        let w = normalize([
            self.lookfrom[0] - self.lookat[0],
            self.lookfrom[1] - self.lookat[1],
            self.lookfrom[2] - self.lookat[2],
        ]);
        let u = normalize(cross(self.vup, w));
        let v = cross(w, u);

        let viewport_u = [
            u[0] * viewport_width,
            u[1] * viewport_width,
            u[2] * viewport_width,
        ];
        let viewport_v = [
            -v[0] * viewport_height,
            -v[1] * viewport_height,
            -v[2] * viewport_height,
        ];

        let pixel_delta_u = [
            viewport_u[0] / self.width as f32,
            viewport_u[1] / self.width as f32,
            viewport_u[2] / self.width as f32,
        ];
        let pixel_delta_v = [
            viewport_v[0] / self.height as f32,
            viewport_v[1] / self.height as f32,
            viewport_v[2] / self.height as f32,
        ];

        let viewport_upper_left = [
            self.lookfrom[0] - self.focus_dist * w[0] - viewport_u[0] / 2.0 - viewport_v[0] / 2.0,
            self.lookfrom[1] - self.focus_dist * w[1] - viewport_u[1] / 2.0 - viewport_v[1] / 2.0,
            self.lookfrom[2] - self.focus_dist * w[2] - viewport_u[2] / 2.0 - viewport_v[2] / 2.0,
        ];

        let top_left_pixel = [
            viewport_upper_left[0] + 0.5 * (pixel_delta_u[0] + pixel_delta_v[0]),
            viewport_upper_left[1] + 0.5 * (pixel_delta_u[1] + pixel_delta_v[1]),
            viewport_upper_left[2] + 0.5 * (pixel_delta_u[2] + pixel_delta_v[2]),
        ];

        let defocus_radius = self.focus_dist * (self.defocus_angle.to_radians() / 2.0).tan();
        let defocus_disk_u = [
            u[0] * defocus_radius,
            u[1] * defocus_radius,
            u[2] * defocus_radius,
        ];
        let defocus_disk_v = [
            v[0] * defocus_radius,
            v[1] * defocus_radius,
            v[2] * defocus_radius,
        ];

        CameraUniform {
            lookfrom: self.lookfrom,
            pad0: 0.0,
            lookat: self.lookat,
            pad1: 0.0,
            vup: self.vup,
            vfov: self.vfov,
            pixel_delta_u,
            pad2: 0.0,
            pixel_delta_v,
            pad3: 0.0,
            top_left_pixel,
            pad4: 0.0,
            defocus_disk_u,
            defocus_angle: self.defocus_angle,
            defocus_disk_v,
            focus_dist: self.focus_dist,
            image_width: self.width,
            image_height: self.height,
            samples_per_pixel: self.samples_per_dispatch,
            max_depth: self.max_depth,
            frame_index: self.frame_index,
            pad5: 0,
            pad6: 0,
            pad7: 0,
        }
    }

    fn scene_spheres() -> Vec<GpuSphere> {
        vec![
            GpuSphere {
                center: [0.0, -100.5, -1.0],
                radius: 100.0,
                mat_type: 0,
                pad0: 0,
                pad1: 0,
                pad2: 0,
                albedo: [0.8, 0.8, 0.0],
                fuzz_or_ior: 0.0,
            },
            GpuSphere {
                center: [0.0, 0.0, -1.2],
                radius: 0.5,
                mat_type: 0,
                pad0: 0,
                pad1: 0,
                pad2: 0,
                albedo: [0.1, 0.2, 0.5],
                fuzz_or_ior: 0.0,
            },
            GpuSphere {
                center: [-1.0, 0.0, -1.0],
                radius: 0.5,
                mat_type: 2,
                pad0: 0,
                pad1: 0,
                pad2: 0,
                albedo: [1.0, 1.0, 1.0],
                fuzz_or_ior: 1.50,
            },
            GpuSphere {
                center: [-1.0, 0.0, -1.0],
                radius: 0.4,
                mat_type: 2,
                pad0: 0,
                pad1: 0,
                pad2: 0,
                albedo: [1.0, 1.0, 1.0],
                fuzz_or_ior: 1.0 / 1.50,
            },
            GpuSphere {
                center: [1.0, 0.0, -1.0],
                radius: 0.5,
                mat_type: 1,
                pad0: 0,
                pad1: 0,
                pad2: 0,
                albedo: [0.8, 0.6, 0.2],
                fuzz_or_ior: 0.0,
            },
        ]
    }

    fn resize(&mut self, new_width: u32, new_height: u32) {
        if new_width == 0 || new_height == 0 {
            return;
        }
        self.width = new_width;
        self.height = new_height;
        self.frame_index = 0;
        self.write_to_b = true;

        let device = self
            .device
            .as_ref()
            .expect("couldn't get device as a referance");
        let queue = self
            .queue
            .as_ref()
            .expect("couldn't get queue as a referance");
        let surface = self
            .surface
            .as_ref()
            .expect("couldn't get surface as a referance");

        let mut surface_config = self
            .surface_config
            .take()
            .expect("couldn't take surface_config as an owned value");
        surface_config.width = new_width;
        surface_config.height = new_height;
        surface.configure(device, &surface_config);
        self.surface_config = Some(surface_config);

        let accum_texture_a = create_accum_texture(device, new_width, new_height);
        let accum_view_a = accum_texture_a.create_view(&Default::default());
        clear_accum_view(device, queue, &accum_view_a);

        let accum_texture_b = create_accum_texture(device, new_width, new_height);
        let accum_view_b = accum_texture_b.create_view(&Default::default());
        clear_accum_view(device, queue, &accum_view_b);

        let camera_buffer = self
            .camera_buffer
            .as_ref()
            .expect("couldn't get camera_buffer as a referance");
        let sphere_buffer = self
            .sphere_buffer
            .as_ref()
            .expect("couldn't get sphere_buffer as a referance");
        let sampler = self
            .sampler
            .as_ref()
            .expect("couldn't get sampler as a refereance");

        let compute_bgl = self
            .compute_pipeline
            .as_ref()
            .expect("couldn't get compute_pipeline as a referance")
            .get_bind_group_layout(0);

        let make_compute_bg = |input: &TextureView, output: &TextureView| {
            device.create_bind_group(&BindGroupDescriptor {
                label: Some("Compute Bind Group"),
                layout: &compute_bgl,
                entries: &[
                    BindGroupEntry {
                        binding: 0,
                        resource: camera_buffer.as_entire_binding(),
                    },
                    BindGroupEntry {
                        binding: 1,
                        resource: sphere_buffer.as_entire_binding(),
                    },
                    BindGroupEntry {
                        binding: 2,
                        resource: BindingResource::TextureView(input),
                    },
                    BindGroupEntry {
                        binding: 3,
                        resource: BindingResource::TextureView(output),
                    },
                ],
            })
        };
        let compute_bind_group_ab = make_compute_bg(&accum_view_a, &accum_view_b);
        let compute_bind_group_ba = make_compute_bg(&accum_view_b, &accum_view_a);

        let render_bind_group_layout = self
            .render_pipeline
            .as_ref()
            .expect("couldn't get render_pipeline as a referance")
            .get_bind_group_layout(0);

        let make_render_bind_group = |view: &TextureView| {
            device.create_bind_group(&BindGroupDescriptor {
                label: Some("Render Bind Group"),
                layout: &render_bind_group_layout,
                entries: &[
                    BindGroupEntry {
                        binding: 0,
                        resource: BindingResource::TextureView(view),
                    },
                    BindGroupEntry {
                        binding: 1,
                        resource: BindingResource::Sampler(sampler),
                    },
                ],
            })
        };
        let render_bind_group_a = make_render_bind_group(&accum_view_a);
        let render_bind_group_b = make_render_bind_group(&accum_view_b);

        self.accum_texture_a = Some(accum_texture_a);
        self.accum_texture_b = Some(accum_texture_b);
        self.accum_view_a = Some(accum_view_a);
        self.accum_view_b = Some(accum_view_b);
        self.compute_bind_group_ab = Some(compute_bind_group_ab);
        self.compute_bind_group_ba = Some(compute_bind_group_ba);
        self.render_bind_group_a = Some(render_bind_group_a);
        self.render_bind_group_b = Some(render_bind_group_b);
    }

    fn render_frame(&mut self) {
        let device = self
            .device
            .as_ref()
            .expect("couldn't get device as a referance");
        let queue = self
            .queue
            .as_ref()
            .expect("couldn't get queue as a referance");
        let surface = self
            .surface
            .as_ref()
            .expect("couldn't get surface as a referance");

        let camera_uniform = self.build_camera_uniform();
        queue.write_buffer(
            self.camera_buffer
                .as_ref()
                .expect("couldn't get cammera buffer as a refernace"),
            0,
            bytes_of(&camera_uniform),
        );

        // wgpu 30: get_current_texture returns CurrentSurfaceTexture (not Result).
        // SurfaceError is gone.
        let frame = match surface.get_current_texture() {
            CurrentSurfaceTexture::Success(frame) => frame,
            CurrentSurfaceTexture::Suboptimal(frame) => frame,
            CurrentSurfaceTexture::Outdated | CurrentSurfaceTexture::Lost => {
                let size = self
                    .window
                    .as_ref()
                    .expect("couldn't get window")
                    .inner_size();
                self.resize(size.width, size.height);
                return;
            }
            _ => return,
        };

        let view = frame.texture.create_view(&TextureViewDescriptor::default());

        let mut encoder = device.create_command_encoder(&CommandEncoderDescriptor {
            label: Some("Frame Encoder"),
        });

        let (compute_bind_group, render_bind_group) = if self.write_to_b {
            (
                self.compute_bind_group_ab
                    .as_ref()
                    .expect("couldn't get compute_bind_group_ab as a refernace"),
                self.render_bind_group_b
                    .as_ref()
                    .expect("couldn't get render_bind_group_b as a refernace"),
            )
        } else {
            (
                self.compute_bind_group_ba
                    .as_ref()
                    .expect("couldn't get compute_bind_group_ab as a refernace"),
                self.render_bind_group_a
                    .as_ref()
                    .expect("couldn't get render_bind_group_b as a refernace"),
            )
        };

        {
            let mut compute_pass = encoder.begin_compute_pass(&ComputePassDescriptor {
                label: Some("Path Trace"),
                timestamp_writes: None,
            });
            compute_pass.set_pipeline(
                self.compute_pipeline
                    .as_ref()
                    .expect("couldn't get compute_pipeline as a referance"),
            );
            compute_pass.set_bind_group(0, compute_bind_group, &[]);
            let wg_x = (self.width + 7) / 8;
            let wg_y = (self.height + 7) / 8;
            compute_pass.dispatch_workgroups(wg_x, wg_y, 1);
        }

        {
            let mut render_pass = encoder.begin_render_pass(&RenderPassDescriptor {
                label: Some("Display"),
                color_attachments: &[Some(RenderPassColorAttachment {
                    view: &view,
                    resolve_target: None,
                    // wgpu 30: new required field.
                    depth_slice: None,
                    ops: Operations {
                        load: LoadOp::Clear(Color::BLACK),
                        store: StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                // wgpu 30: new required field.
                multiview_mask: None,
            });
            render_pass.set_pipeline(
                self.render_pipeline
                    .as_ref()
                    .expect("couldn't get render_pipeline as a referance"),
            );
            render_pass.set_bind_group(0, render_bind_group, &[]);
            render_pass.draw(0..3, 0..1);
        }

        queue.submit(Some(encoder.finish()));
        // wgpu 30: SurfaceTexture::present was removed. Use Queue::present.
        queue.present(frame);

        self.write_to_b = !self.write_to_b;
        self.frame_index = self.frame_index.saturating_add(1);

        if self.frame_index % 30 == 0 {
            print!(
                "\rSamples: {:5}   ",
                self.frame_index * self.samples_per_dispatch
            );
            let _ = Write::flush(&mut io::stdout());
        }
    }
}

// ---------------------------------------------------------------------------
// winit ApplicationHandler
// ---------------------------------------------------------------------------

impl ApplicationHandler for App {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.window.is_some() {
            return;
        }

        let attributes = Window::default_attributes()
            .with_title("Sopener")
            .with_inner_size(LogicalSize::new(self.width, self.height));

        let window = Arc::new(
            event_loop
                .create_window(attributes)
                .expect("Failed to create window"),
        );

        self.init_wgpu(window, event_loop.owned_display_handle());
    }

    fn window_event(&mut self, event_loop: &ActiveEventLoop, _id: WindowId, event: WindowEvent) {
        match event {
            WindowEvent::CloseRequested => {
                println!("Closing.");
                event_loop.exit();
            }
            WindowEvent::Resized(size) => {
                self.resize(size.width, size.height);
            }
            WindowEvent::RedrawRequested => {
                self.render_frame();
            }
            WindowEvent::KeyboardInput { event, .. } => {
                if event.state.is_pressed() {
                    let mut moved = false;
                    let move_step = 0.1;
                    let look_step = 0.05;

                    let fwd = normalize([
                        self.lookat[0] - self.lookfrom[0],
                        self.lookat[1] - self.lookfrom[1],
                        self.lookat[2] - self.lookfrom[2],
                    ]);
                    let right = normalize(cross(fwd, self.vup));
                    let up = cross(right, fwd);

                    let mut offset = [0.0, 0.0, 0.0];
                    let mut new_dir = fwd;

                    match event.physical_key {
                        // Quit
                        PhysicalKey::Code(KeyCode::Escape) | PhysicalKey::Code(KeyCode::KeyQ) => {
                            println!("Quit.");
                            event_loop.exit();
                        }
                        // Reset
                        PhysicalKey::Code(KeyCode::KeyR) => {
                            self.reset_accumulation();
                            println!("Accumulation reset.");
                        }

                        // Movement (Translate)
                        PhysicalKey::Code(KeyCode::KeyW) => {
                            offset = [fwd[0] * move_step, fwd[1] * move_step, fwd[2] * move_step];
                            moved = true;
                        }
                        PhysicalKey::Code(KeyCode::KeyS) => {
                            offset = [
                                -fwd[0] * move_step,
                                -fwd[1] * move_step,
                                -fwd[2] * move_step,
                            ];
                            moved = true;
                        }
                        PhysicalKey::Code(KeyCode::KeyA) => {
                            offset = [
                                -right[0] * move_step,
                                -right[1] * move_step,
                                -right[2] * move_step,
                            ];
                            moved = true;
                        }
                        PhysicalKey::Code(KeyCode::KeyD) => {
                            offset = [
                                right[0] * move_step,
                                right[1] * move_step,
                                right[2] * move_step,
                            ];
                            moved = true;
                        }
                        PhysicalKey::Code(KeyCode::Space) => {
                            offset = [up[0] * move_step, up[1] * move_step, up[2] * move_step];
                            moved = true;
                        }
                        PhysicalKey::Code(KeyCode::ShiftLeft)
                        | PhysicalKey::Code(KeyCode::ShiftRight) => {
                            offset = [-up[0] * move_step, -up[1] * move_step, -up[2] * move_step];
                            moved = true;
                        }

                        // Look (Rotate)
                        PhysicalKey::Code(KeyCode::ArrowUp) => {
                            new_dir = rotate_axis(fwd, right, look_step);
                            moved = true;
                        }
                        PhysicalKey::Code(KeyCode::ArrowDown) => {
                            new_dir = rotate_axis(fwd, right, -look_step);
                            moved = true;
                        }
                        PhysicalKey::Code(KeyCode::ArrowLeft) => {
                            new_dir = rotate_axis(fwd, self.vup, look_step);
                            moved = true;
                        }
                        PhysicalKey::Code(KeyCode::ArrowRight) => {
                            new_dir = rotate_axis(fwd, self.vup, -look_step);
                            moved = true;
                        }
                        _ => {}
                    }

                    if moved {
                        if offset != [0.0, 0.0, 0.0] {
                            self.lookfrom[0] += offset[0];
                            self.lookfrom[1] += offset[1];
                            self.lookfrom[2] += offset[2];
                            self.lookat[0] += offset[0];
                            self.lookat[1] += offset[1];
                            self.lookat[2] += offset[2];
                        }
                        if new_dir != fwd {
                            self.lookat[0] = self.lookfrom[0] + new_dir[0];
                            self.lookat[1] = self.lookfrom[1] + new_dir[1];
                            self.lookat[2] = self.lookfrom[2] + new_dir[2];
                        }

                        // Reset accumulation so the image doesn't smear
                        self.reset_accumulation();
                    }
                }
            }
            _ => {}
        }
    }

    fn about_to_wait(&mut self, _event_loop: &ActiveEventLoop) {
        if let Some(w) = &self.window {
            w.request_redraw();
        }
    }
}

impl Default for App {
    fn default() -> Self {
        Self {
            window: None,
            device: None,
            queue: None,
            surface: None,
            surface_config: None,
            compute_pipeline: None,
            render_pipeline: None,
            camera_buffer: None,
            sphere_buffer: None,
            sampler: None,

            accum_texture_a: None,
            accum_texture_b: None,
            accum_view_a: None,
            accum_view_b: None,
            compute_bind_group_ab: None,
            compute_bind_group_ba: None,
            render_bind_group_a: None,
            render_bind_group_b: None,
            write_to_b: true,

            width: 1366,
            height: 768,
            frame_index: 0,
            samples_per_dispatch: 8,
            max_depth: 10,

            lookfrom: [-2.0, 2.0, 1.0],
            lookat: [0.0, 0.0, -1.0],
            vup: [0.0, 1.0, 0.0],
            vfov: 50.0,
            defocus_angle: 0.0,
            focus_dist: 3.92,
        }
    }
}

fn main() {
    env_logger::init();

    let event_loop = EventLoop::new().expect("Failed to create event loop");
    event_loop.set_control_flow(ControlFlow::Poll);

    let mut app = App::default();
    event_loop.run_app(&mut app).expect("Event loop error");
}

// ---------------------------------------------------------------------------
// Math Helpers
// ---------------------------------------------------------------------------

fn normalize(v: [f32; 3]) -> [f32; 3] {
    let len = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
    if len > 0.0 {
        [v[0] / len, v[1] / len, v[2] / len]
    } else {
        v
    }
}

fn cross(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

/// Rotate vector `v` around `axis` by `angle` radians using Rodrigues' formula.
fn rotate_axis(v: [f32; 3], axis: [f32; 3], angle: f32) -> [f32; 3] {
    let (s, c) = angle.sin_cos();
    let axis = normalize(axis);
    let dot = v[0] * axis[0] + v[1] * axis[1] + v[2] * axis[2];
    let cross_prod = cross(axis, v);
    [
        v[0] * c + cross_prod[0] * s + axis[0] * dot * (1.0 - c),
        v[1] * c + cross_prod[1] * s + axis[1] * dot * (1.0 - c),
        v[2] * c + cross_prod[2] * s + axis[2] * dot * (1.0 - c),
    ]
}

// ---------------------------------------------------------------------------
// WGPU Helpers
// ---------------------------------------------------------------------------

fn clear_accum_view(device: &Device, queue: &Queue, view: &TextureView) {
    let mut encoder = device.create_command_encoder(&CommandEncoderDescriptor {
        label: Some("Clear Accum"),
    });
    {
        let _pass = encoder.begin_render_pass(&RenderPassDescriptor {
            label: Some("Clear Accum"),
            color_attachments: &[Some(RenderPassColorAttachment {
                view,
                resolve_target: None,
                // wgpu 30: depth_slice field is required (None for 2D).
                depth_slice: None,
                ops: Operations {
                    load: LoadOp::Clear(Color::BLACK),
                    store: StoreOp::Store,
                },
            })],
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
            // wgpu 30: multiview_mask field is required.
            multiview_mask: None,
        });
    }
    queue.submit(Some(encoder.finish()));
}

fn create_accum_texture(device: &Device, width: u32, height: u32) -> Texture {
    device.create_texture(&TextureDescriptor {
        label: Some("Accumulation Texture"),
        texture_binding_view_dimension: Default::default(),
        size: Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: TextureDimension::D2,
        format: TextureFormat::Rgba16Float,
        usage: TextureUsages::STORAGE_BINDING
            | TextureUsages::TEXTURE_BINDING
            | TextureUsages::RENDER_ATTACHMENT,
        view_formats: &[],
    })
}
