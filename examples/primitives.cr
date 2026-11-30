require "garnet-platform-glfw"
require "../src/garnet-renderer-gl"

alias G = Garnet::Graphics

# Two atlas regions share this one immutable RGBA allocation.
texture = G::Texture.new(G::Image.new(2, 2,
  Bytes[240, 60, 40, 255, 40, 180, 240, 255,
    250, 180, 40, 255, 80, 240, 150, 255]))
mesh = G::Mesh.new(
  G::Stream(Float32).new([-0.8_f32, 0.8_f32, -0.8_f32, -0.8_f32, 0.8_f32, 0.8_f32, 0.8_f32, -0.8_f32]),
  G::Stream(Float32).new([0_f32, 0_f32, 0_f32, 1_f32, 1_f32, 0_f32, 1_f32, 1_f32]),
  G::Stream(UInt32).new([0_u32, 1_u32, 2_u32, 2_u32, 1_u32, 3_u32]))
left_material = G::Material.new(G::TextureRegion.new(texture, 0, 0, 1, 2))
right_material = G::Material.new(G::TextureRegion.new(texture, 1, 0, 1, 2))

Garnet::Platform::GLFWHost.open(800, 500, "Garnet — immutable graphics primitives") do |host|
  renderer = Garnet::OpenGL::Renderer.new
  begin
    # Keep one GPU-backed offscreen version; no readback occurs.
    baked = renderer.render([G::Draw.new(mesh, right_material)], G::RenderTarget.new(128, 128))
    baked_material = G::Material.new(G::TextureRegion.new(baked))
    started = Time.instant
    frames = 0
    frame_limit = ENV["GARNET_EXAMPLE_FRAMES"]?.try(&.to_i)
    until host.closed?
      host.poll_events
      positions = mesh.positions.to_a
      positions[4] += (::Math.sin((Time.instant - started).total_seconds) * 0.15).to_f32
      deformed = mesh.with_positions(G::Stream(Float32).new(positions))
      left = G::Draw.new(deformed, left_material,
        Garnet::Math::Mat4.identity.translate(-0.5_f32, 0_f32).scale(0.5_f32, 0.8_f32))
      right = G::Draw.new(mesh, baked_material,
        Garnet::Math::Mat4.identity.translate(0.5_f32, 0_f32).scale(0.5_f32, 0.8_f32))
      renderer.present([left, right], *host.framebuffer_size)
      host.swap_buffers
      # Conservative, bounded baseline: evict every second. More advanced
      # residency and asynchronous fence retirement are deliberately deferred.
      frames += 1
      renderer.evict if frames % 60 == 0
      break if frame_limit && frames >= frame_limit
    end
  ensure
    renderer.close # before the host releases its current context
  end
end
