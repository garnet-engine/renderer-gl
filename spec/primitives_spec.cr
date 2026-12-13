require "spec"
require "file/tempfile"
require "garnet-platform-glfw"
require "../src/garnet-renderer-gl"

alias G = Garnet::Graphics

def quad
  G::Mesh.new(
    G::Stream(Float32).new([-1_f32, 1_f32, -1_f32, -1_f32, 1_f32, 1_f32, 1_f32, -1_f32]),
    G::Stream(Float32).new([0_f32, 0_f32, 0_f32, 1_f32, 1_f32, 0_f32, 1_f32, 1_f32]),
    G::Stream(UInt32).new([0_u32, 1_u32, 2_u32, 2_u32, 1_u32, 3_u32]))
end

def pixel(renderer : Garnet::OpenGL::Renderer, texture : G::Texture, x : Int32, y : Int32)
  image = renderer.readback(texture)
  start = y * image.row_stride + x * 4
  (0...4).map { |i| image.pixels[start + i] }
end

describe "standalone OpenGL primitives" do
  it "shares a storage image across texture views only on targets with native image bindings" do
    Garnet::Platform::GLFWHost.open(8, 8, "Storage image views", visible: false) do |_host|
      renderer = Garnet::OpenGL::Renderer.new
      begin
        image = G::StorageImage.new(4, 4, G::ColorFormat::RGBA8)
        {% if flag?(:wasm32) %}
          expect_raises(G::IncompatibleDevice) { renderer.prepare(image.to_texture) }
        {% else %}
          first = renderer.prepare(image.to_texture)
          second = renderer.prepare(image.to_texture)
          second.handle.should be(first.handle)
        {% end %}
      ensure
        renderer.close
      end
    end
  end

  it "uploads a StreamingTexture's latest published pixels once per revision" do
    Garnet::Platform::GLFWHost.open(8, 8, "Streaming texture", visible: false) do |_host|
      renderer = Garnet::OpenGL::Renderer.new
      begin
        stream = G::StreamingTexture.new(1, 1, color_space: G::ColorSpace::Linear)
        target = G::RenderTarget.new(4, 4)
        quad = G::Draw.new(G::Drawing::QUAD, G::Material.new(stream.region))
        stream.update(Bytes[255, 0, 0, 255])
        drawing = G::Drawing.record { |canvas| canvas.scale(4_f32, 4_f32); canvas.draw_mesh(G::Drawing::QUAD, G::Material.new(stream.region)) }
        pixel(renderer, renderer.render(drawing, target), 2, 2).should eq([255, 0, 0, 255])
        native = renderer.prepare(stream.texture)
        native.stream_revision.should eq(stream.revision)
        stream.write { |pixels| pixels.copy_from(Bytes[0, 255, 0, 255]) }
        pixel(renderer, renderer.render(drawing, target), 2, 2).should eq([0, 255, 0, 255])
        renderer.prepare(stream.texture).should be(native)
        quad.material.region.texture.should eq(stream.texture)
      ensure
        renderer.close
      end
    end
  end

  it "reuses scene and composite storage after presenting a frame" do
    Garnet::Platform::GLFWHost.open(8, 8, "Frame storage", visible: false) do |host|
      renderer = Garnet::OpenGL::Renderer.new
      begin
        target = G::RenderTarget.new(8, 8)
        retained = renderer.render([] of G::Draw, target)
        resources = Set(UInt64).new
        4.times do |index|
          renderer.with_frame_targets do
            red = index.even?
            color = Garnet::Color.new(red ? 1_f32 : 0_f32, red ? 0_f32 : 1_f32, 0_f32, 1_f32)
            frame = G::Frame3D.new([] of G::Draw3D, Garnet::Math::Mat4.identity, target, color)
            scene = renderer.render(frame)
            composite = renderer.render([G::Draw.new(quad, G::Material.new(G::TextureRegion.new(scene)))], target)
            scene.resource.same?(composite.resource).should be_false
            resources << scene.resource.object_id << composite.resource.object_id
            pixel(renderer, composite, 4, 4).should eq(red ? [255, 0, 0, 255] : [0, 255, 0, 255])
          end
        end
        resources.size.should eq(2)
        pixel(renderer, retained, 4, 4).should eq([0, 0, 0, 0])
      ensure
        renderer.close
      end
    end
  end

  it "renders atlas regions, preserves output versions and shares cached storage" do
    Garnet::Platform::GLFWHost.open(32, 32, "Graphics integration", visible: false) do |host|
      renderer = Garnet::OpenGL::Renderer.new
      begin
        mesh = quad
        image = G::Image.new(2, 1, Bytes[255, 0, 0, 255, 0, 255, 0, 255], color_space: G::ColorSpace::Linear)
        texture = G::Texture.new(image)
        left = G::Draw.new(mesh, G::Material.new(G::TextureRegion.new(texture, 0, 0, 1, 1)))
        right = G::Draw.new(mesh, G::Material.new(G::TextureRegion.new(texture, 1, 0, 1, 1)))
        target = G::RenderTarget.new(8, 8)
        red = renderer.render([left], target)
        pixel(renderer, red, 4, 4).should eq([255_u8, 0_u8, 0_u8, 255_u8])
        renderer.cached_texture_count.should eq(1)
        renderer.cached_stream_count.should eq(3)
        green = renderer.render([right], target)
        pixel(renderer, green, 4, 4).should eq([0_u8, 255_u8, 0_u8, 255_u8])
        pixel(renderer, red, 4, 4).should eq([255_u8, 0_u8, 0_u8, 255_u8])
        renderer.cached_texture_count.should eq(1)
        renderer.cached_stream_count.should eq(3)
        second_pass = renderer.render([G::Draw.new(mesh, G::Material.new(G::TextureRegion.new(red)))], target)
        pixel(renderer, second_pass, 4, 4).should eq(pixel(renderer, red, 4, 4))
        changed = left
        changed.mesh = mesh.with_positions(G::Stream(Float32).new(mesh.positions.map { |v| v * 0.5_f32 }))
        smaller = renderer.render([changed], target)
        pixel(renderer, smaller, 0, 0).should eq([0_u8, 0_u8, 0_u8, 0_u8])
        pixel(renderer, smaller, 4, 4).should eq([255_u8, 0_u8, 0_u8, 255_u8])
        renderer.cached_stream_count.should eq(4)
        renderer.present([left], *host.framebuffer_size)
        host.swap_buffers
        host.poll_events
        renderer.evict
        renderer.cached_stream_count.should eq(0)
        renderer.cached_texture_count.should eq(0)
        pixel(renderer, renderer.render([left], target), 4, 4).should eq(pixel(renderer, red, 4, 4))
        LibGL.get_error.should eq(LibGL::NO_ERROR)
      ensure
        renderer.close
      end
      renderer.close
      expect_raises(Exception, /closed/) { renderer.render([] of G::Draw, G::RenderTarget.new(1, 1)) }
    end
  end

  it "preserves image row orientation, padded stride and premultiplied output" do
    Garnet::Platform::GLFWHost.open(8, 8, "Rows", visible: false) do |host|
      renderer = Garnet::OpenGL::Renderer.new
      begin
        bytes = Bytes[255, 0, 0, 128, 7, 7, 7, 7, 0, 0, 255, 255, 7, 7, 7, 7]
        texture = G::Texture.new(G::Image.new(1, 2, bytes, row_stride: 8, color_space: G::ColorSpace::Linear))
        result = renderer.render([G::Draw.new(quad, G::Material.new(G::TextureRegion.new(texture)))], G::RenderTarget.new(4, 4))
        pixel(renderer, result, 1, 0).should eq([128_u8, 0_u8, 0_u8, 128_u8])
        pixel(renderer, result, 1, 3).should eq([0_u8, 0_u8, 255_u8, 255_u8])
        result.resource.info.alpha_mode.should eq(G::AlphaMode::Premultiplied)
        again = renderer.render([G::Draw.new(quad, G::Material.new(G::TextureRegion.new(result)))], G::RenderTarget.new(4, 4))
        pixel(renderer, again, 1, 0).should eq(pixel(renderer, result, 1, 0))
      ensure
        renderer.close
      end
    end
  end
end

describe "graphics color and composition" do
  it "decodes sRGB, applies tint/transform and preserves transparent draw order" do
    Garnet::Platform::GLFWHost.open(8, 8, "Color", visible: false) do |host|
      renderer = Garnet::OpenGL::Renderer.new
      begin
        mesh = quad
        gray = G::Texture.new(G::Image.new(1, 1, Bytes[128, 128, 128, 255]))
        linear = renderer.render([G::Draw.new(mesh, G::Material.new(G::TextureRegion.new(gray)))], G::RenderTarget.new(4, 4))
        pixel(renderer, linear, 2, 2)[0].should be_close(55, 1)
        red = G::Texture.new(G::Image.new(1, 1, Bytes[255, 0, 0, 128], color_space: G::ColorSpace::Linear))
        blue = G::Texture.new(G::Image.new(1, 1, Bytes[0, 0, 255, 128], color_space: G::ColorSpace::Linear))
        a = G::Draw.new(mesh, G::Material.new(G::TextureRegion.new(red)))
        b = G::Draw.new(mesh, G::Material.new(G::TextureRegion.new(blue),
          G::Sampler.new(G::Filter::Linear), Garnet::Color.new(1_f32, 1_f32, 1_f32, 0.5_f32)))
        a.transform = a.transform.scale(0.5_f32, 0.5_f32)
        first = renderer.render([a, b], G::RenderTarget.new(4, 4))
        second = renderer.render([b, a], G::RenderTarget.new(4, 4))
        pixel(renderer, first, 2, 2)[0].should be < pixel(renderer, second, 2, 2)[0]
        pixel(renderer, first, 0, 0)[0].should eq(0)
        renderer.collect
        renderer.cached_texture_count.should be >= 2
      ensure
        renderer.close
      end
    end
  end

  it "rejects nested hosts and releases the session after an exception" do
    expect_raises(Exception, "test failure") do
      Garnet::Platform::GLFWHost.open(4, 4, "Cleanup", visible: false) do |host|
        expect_raises(Exception, /already active/) do
          Garnet::Platform::GLFWHost.open(4, 4, "Nested", visible: false) { }
        end
        raise "test failure"
      end
    end
    Garnet::Platform::GLFWHost.open(4, 4, "Recovered", visible: false) do |host|
      host.framebuffer_size[0].should be > 0
    end
  end
end

class CountingSource < Garnet::Content::Source
  getter opens = 0
  getter readers = [] of IO

  def initialize(@bytes : Bytes)
  end

  def open : IO
    @opens += 1
    reader = IO::Memory.new(@bytes, false)
    @readers << reader
    reader
  end
end

describe "source preparation and native ownership" do
  it "opens only on cache miss and preserves retained native references through eviction" do
    Garnet::Platform::GLFWHost.open(8, 8, "Sources", visible: false) do |host|
      renderer = Garnet::OpenGL::Renderer.new
      begin
        source = CountingSource.new(Bytes[255, 0, 0, 255])
        info = G::ImageInfo.new(1, 1, color_space: G::ColorSpace::Linear)
        texture = G::Texture.new(G::TextureResource.new(info, source, G::RGBA8Decoder.new(info)))
        source.opens.should eq(0)
        native = texture.to_gpu(renderer)
        source.opens.should eq(1)
        source.readers.all?(&.closed?).should be_true
        texture.to_gpu(renderer).same?(native).should be_true
        source.opens.should eq(1)
        retained = renderer.texture(native)
        renderer.evict
        retained.to_gpu(renderer).same?(native).should be_true
        pixel(renderer, retained, 0, 0).should eq([255_u8, 0_u8, 0_u8, 255_u8])
        texture.to_gpu(renderer).same?(native).should be_false
        source.opens.should eq(2)
        another = Garnet::OpenGL::Renderer.new
        begin
          expect_raises(G::IncompatibleDevice) { retained.to_gpu(another) }
        ensure
          another.close
        end
      ensure
        renderer.close
      end
    end
  end

  it "keeps produced textures on GPU and closes readers on decode failure" do
    Garnet::Platform::GLFWHost.open(8, 8, "Output", visible: false) do |host|
      renderer = Garnet::OpenGL::Renderer.new
      begin
        output = renderer.render([] of G::Draw, G::RenderTarget.new(4, 4))
        output.resource.source.should be_a(G::NativeTextureSource)
        output.to_gpu(renderer).same?(output.to_gpu(renderer)).should be_true
        retained = output.to_gpu(renderer)
        renderer.evict
        output.to_gpu(renderer).same?(retained).should be_true
        source = CountingSource.new(Bytes[1])
        info = G::ImageInfo.new(1, 1)
        bad = G::Texture.new(G::TextureResource.new(info, source, G::RGBA8Decoder.new(info)))
        expect_raises(IO::EOFError) { bad.to_gpu(renderer) }
        source.readers.all?(&.closed?).should be_true
      ensure
        renderer.close
      end
    end
  end
end

describe "disk-backed GPU cache" do
  it "renders resident content after its file disappears, and fails visibly after eviction" do
    File.tempfile("garnet-gpu-source") do |file|
      file.write(Bytes[40, 80, 120, 255]); file.flush
      source = Garnet::Content::FileSource.new(file.path)
      info = G::ImageInfo.new(1, 1, color_space: G::ColorSpace::Linear)
      texture = G::Texture.new(G::TextureResource.new(info, source, G::RGBA8Decoder.new(info)))
      Garnet::Platform::GLFWHost.open(4, 4, "Disk cache", visible: false) do |host|
        renderer = Garnet::OpenGL::Renderer.new
        begin
          native = texture.to_gpu(renderer)
          File.delete(file.path)
          texture.to_gpu(renderer).same?(native).should be_true
          pixel(renderer, texture, 0, 0).should eq([40_u8, 80_u8, 120_u8, 255_u8])
          renderer.evict
          expect_raises(File::Error) { texture.to_gpu(renderer) }
        ensure
          renderer.close
        end
      end
    end
  end
end

describe "dynamic textures and presented frames" do
  it "updates a region in place and captures top-down presented pixels" do
    Garnet::Platform::GLFWHost.open(16, 16, "Texture update", visible: false) do |host|
      renderer = Garnet::OpenGL::Renderer.new
      begin
        texture = renderer.dynamic_texture(2, 2)
        native = renderer.prepare(texture)
        renderer.update_texture(texture, Bytes[0, 0, 0, 255, 0, 0, 0, 255, 0, 0, 0, 255, 0, 0, 0, 255])
        renderer.update_texture(texture, Bytes[255, 0, 0, 255, 0, 0, 0, 0, 0, 255, 0, 255],
          width: 1, height: 2, stride: 8)
        renderer.prepare(texture).should be(native)
        pixel(renderer, texture, 0, 0).should eq([255, 0, 0, 255])
        pixel(renderer, texture, 0, 1).should eq([0, 255, 0, 255])
        expect_raises(ArgumentError) { renderer.update_texture(texture, Bytes.new(4), x: 2, width: 1, height: 1) }
        w, h = host.framebuffer_size
        renderer.frame_profiler.enabled = true
        renderer.profile_frame do
          renderer.with_pass_hint("display") { renderer.present(texture, w, h) }
        end
        dump = renderer.frame_profiler.latest.should_not be_nil
        dump.passes.map(&.name).should eq(["display"])
        pass = dump.passes.first
        {pass.width, pass.height, pass.format, pass.draws}.should eq({w, h, "rgba8", 1})
        frame = renderer.capture_frame(w, h)
        frame.pixels[(h // 4 * frame.row_stride + w // 4 * 4)].should be > 180
        frame.pixels[(h * 3 // 4 * frame.row_stride + w // 4 * 4 + 1)].should be > 180
      ensure
        renderer.close
      end
    end
  end
end

# The light view and color view are rendered consecutively on the same owner.
class Garnet::OpenGL::Renderer
  def spec_depth_attachment(width, height)
    depth_3d(G::RenderTarget.new(width, height))
  end
end

it "retains the depth attachments for alternating shadow and color extents" do
  Garnet::Platform::GLFWHost.open(8, 8, "Depth storage", visible: false) do |_|
    renderer = Garnet::OpenGL::Renderer.new
    begin
      shadow = renderer.spec_depth_attachment(4, 4)
      color = renderer.spec_depth_attachment(8, 8)
      renderer.spec_depth_attachment(4, 4).same?(shadow).should be_true
      renderer.spec_depth_attachment(8, 8).same?(color).should be_true
    ensure
      renderer.close
    end
  end
end

it "reports resident file textures without triggering an upload" do
  Garnet::Platform::GLFWHost.open(8, 8, "Prepared textures", visible: false) do |_|
    renderer = Garnet::OpenGL::Renderer.new
    begin
      texture = G::Drawing.white
      renderer.prepared?(texture).should be_false
      renderer.cached_texture_count.should eq(0)
      renderer.prepare(texture)
      renderer.prepared?(texture).should be_true
      renderer.evict
      renderer.prepared?(texture).should be_false
    ensure
      renderer.close
    end
  end
end

it "draws outline shells at a constant pixel width and contour lines from depth" do
  Garnet::Platform::GLFWHost.open(8, 8, "Outlines", visible: false) do |_|
    renderer = Garnet::OpenGL::Renderer.new
    begin
      matrix = Garnet::Math::Mat4
      stream = G::Stream(Float32)
      camera = matrix.perspective((Math::PI / 2).to_f32, 2_f32, 0.1_f32, 50_f32)
      corners = [-1_f32, -1_f32, 0_f32, 1_f32, -1_f32, 0_f32, 1_f32, 1_f32, 0_f32, -1_f32, 1_f32, 0_f32]
      indices = G::Stream(UInt32).new([0_u32, 1_u32, 2_u32, 0_u32, 2_u32, 3_u32])
      square = G::Mesh3D.new(stream.new(corners), indices, normals: stream.new(corners))
      target = G::RenderTarget.new(160, 80)
      plain = G::Material3D.new(tint: Garnet::Color.new(1_f32, 0_f32, 0_f32, 1_f32), unlit: true)
      shell = G::Material3D.new(tint: Garnet::Color.new(1_f32, 0_f32, 0_f32, 1_f32), unlit: true, outline_pixels: 2)
      row = ->(texture : G::Texture) do
        image = renderer.readback(texture)
        (0...160).map { |x| image.pixels[40 * image.row_stride + x * 4] }
      end
      {-3_f32, -12_f32}.each do |z|
        at = matrix.identity.translate(0_f32, 0_f32, z)
        widths = {plain, shell}.map do |material|
          row.call(renderer.render(G::Frame3D.new([G::Draw3D.new(square, at, material: material)], camera, target, outline_scale: 2))).count(&.> 128)
        end
        (widths[1] - widths[0]).should be_close(8, 1)
      end
      wall = G::Draw3D.new(G::Mesh3D.new(stream.new(corners.map_with_index { |v, i| i % 3 == 2 ? v : v * 60 }), indices),
        matrix.identity.translate(0_f32, 0_f32, -20_f32), material: G::Material3D.new(unlit: true))
      near = G::Draw3D.new(square, matrix.identity.translate(0_f32, 0_f32, -3_f32), material: G::Material3D.new(unlit: true))
      frame = G::Frame3D.new([wall, near], camera, target, edges: G::Edges3D.new(contour_pixels: 2))
      row.call(renderer.render(frame)).count(&.< 60).should be_close(4, 1)
    ensure
      renderer.close
    end
  end
end

it "multisamples 3D frames at 4x and resolves depth for SSAO, edge lines and soft depth" do
  Garnet::Platform::GLFWHost.open(8, 8, "MSAA", visible: false) do |_|
    renderer = Garnet::OpenGL::Renderer.new
    begin
      matrix = Garnet::Math::Mat4
      stream = G::Stream(Float32)
      channel = ->(image : G::Image, offset : Int32) do
        (0...image.height).flat_map { |y| (0...image.width).map { |x| image.pixels[y * image.row_stride + x * 4 + offset].to_i } }
      end
      ortho = matrix.orthographic(2_f32, 2_f32, 0.1_f32, 20_f32)
      tilted = matrix.identity.translate(0_f32, 0_f32, -2_f32).rotate_z(0.37_f32).translate(-0.5_f32, 0.5_f32, 0_f32)
      quad = G::Draw3D.new(G::Mesh3D::PLANE, tilted, material: G::Material3D.new(unlit: true))
      hard, smooth = {1, 4}.map do |msaa|
        channel.call(renderer.readback(renderer.render(G::Frame3D.new([quad], ortho, G::RenderTarget.new(32, 32, msaa: msaa)))), 3)
      end
      hard.all? { |alpha| alpha == 0 || alpha == 255 }.should be_true
      smooth.count { |alpha| 0 < alpha < 255 }.should be > 20
      smooth.zip(hard).count { |multi, single| (multi == 0 || multi == 255) && multi != single }.should eq(0)

      # SSAO and edge lines over a floor meeting a wall read a resolve of the multisampled depth.
      eye = Garnet::Math::Vec3.new(0_f32, 1.5_f32, 1_f32)
      camera = matrix.perspective((Math::PI / 3).to_f32, 1_f32, 0.2_f32, 30_f32) *
               matrix.look_at(eye, Garnet::Math::Vec3.new(0_f32, -0.5_f32, -4_f32), Garnet::Math::Vec3.new(0_f32, 1_f32, 0_f32))
      indices = G::Stream(UInt32).new([0_u32, 1_u32, 2_u32, 0_u32, 2_u32, 3_u32])
      floor = G::Mesh3D.new(stream.new([-8_f32, -1_f32, -4_f32, 8_f32, -1_f32, -4_f32, 8_f32, -1_f32, 2_f32, -8_f32, -1_f32, 2_f32]), indices)
      wall = G::Mesh3D.new(stream.new([-8_f32, -1_f32, -4_f32, 8_f32, -1_f32, -4_f32, 8_f32, 5_f32, -4_f32, -8_f32, 5_f32, -4_f32]), indices)
      white = G::Material3D.new(unlit: true)
      scene = [G::Draw3D.new(floor, material: white), G::Draw3D.new(wall, material: white)]
      ssao = G::SSAO3D.new(radius: 1.5_f32, intensity: 1.1_f32, bias: 0.03_f32, samples: 12)
      edges = G::Edges3D.new(contour_pixels: 1, crease_pixels: 1, crease_angle: 45)
      single, multi = {1, 4}.map do |msaa|
        frame = G::Frame3D.new(scene, camera, G::RenderTarget.new(48, 48, msaa: msaa), Garnet::Color::BLACK, eye: eye, ssao: ssao, edges: edges)
        channel.call(renderer.readback(renderer.render(frame)), 0)
      end
      multi.min.should be < 200
      multi[48 * 6 + 24].should be > 240
      (single.zip(multi).sum { |low, high| (low - high).abs } / single.size.to_f).should be < 8.0

      # A soft blended quad feathers where it meets an opaque ramp, from resolved scene depth.
      ramp = G::Draw3D.new(G::Mesh3D.new(stream.new([-2_f32, -2_f32, -2_f32, 2_f32, -2_f32, -8_f32, 2_f32, 2_f32, -8_f32, -2_f32, 2_f32, -2_f32]), indices),
        material: G::Material3D.new(tint: Garnet::Color.new(0_f32, 0_f32, 1_f32, 1_f32), unlit: true))
      soft = G::Draw3D.new(G::Mesh3D.new(stream.new([-2_f32, -2_f32, -3_f32, 2_f32, -2_f32, -3_f32, 2_f32, 2_f32, -3_f32, -2_f32, 2_f32, -3_f32]), indices),
        material: G::Material3D.new(tint: Garnet::Color.new(1_f32, 0_f32, 0_f32, 1_f32), alpha: :blend, unlit: true, soft_depth: 2_f32))
      feathered = channel.call(renderer.readback(renderer.render(G::Frame3D.new([ramp, soft], matrix.orthographic(4_f32, 4_f32, 0.1_f32, 20_f32),
        G::RenderTarget.new(64, 64, msaa: 4), Garnet::Color::BLACK))), 0)
      feathered[64 * 32 + 13].should be < 60
      feathered[64 * 32 + 54].should eq(255)
    ensure
      renderer.close
    end
  end
end

it "batches 2D uniform blocks across default paint and gradient draws with nested hardware scissors" do
  Garnet::Platform::GLFWHost.open(8, 8, "Batch2D", visible: false) do |_|
    renderer = Garnet::OpenGL::Renderer.new
    begin
      renderer.transient_active_limit = 0_i64
      red = G::Drawing.record do |canvas|
        canvas.scale(24_f32, 24_f32)
        canvas.draw_mesh(G::Drawing::QUAD, G::Material.new(G::TextureRegion.new(G::Drawing.white), tint: Garnet::Color.new(1_f32, 0_f32, 0_f32, 1_f32)))
      end
      stops = [G::GradientStop.new(0_f32, Garnet::Color.new(0_f32, 0_f32, 1_f32, 1_f32)),
               G::GradientStop.new(1_f32, Garnet::Color.new(0_f32, 1_f32, 0_f32, 1_f32))]
      grad = G::LinearGradient.new(0_f32, 0_f32, 24_f32, 0_f32, stops)
      bg = G::Drawing.record do |canvas|
        canvas.scale(24_f32, 24_f32)
        canvas.draw_mesh(G::Drawing::QUAD, G::Material.new(G::TextureRegion.new(G::Drawing.white), gradient: grad))
      end
      inner = G::RectangleClipOp.new(red, G::RectangleClip.new(12_f32, 12_f32), Garnet::Math::Mat4.identity.translate(8_f32, 6_f32))
      outer = G::RectangleClipOp.new(G::Drawing.adopt([inner.as(G::DrawingOp)]), G::RectangleClip.new(16_f32, 16_f32), Garnet::Math::Mat4.identity)
      drawing = G::Drawing.adopt([G::PictureOp.new(bg).as(G::DrawingOp), outer.as(G::DrawingOp)])
      texture = renderer.render(drawing, G::RenderTarget.new(24, 24), samples: 1)
      pixel(renderer, texture, 10, 10).should eq([255_u8, 0_u8, 0_u8, 255_u8])
      pixel(renderer, texture, 15, 15).should eq([255_u8, 0_u8, 0_u8, 255_u8])
      pixel(renderer, texture, 18, 10)[0].should eq(0_u8)
      pixel(renderer, texture, 2, 2)[2].should be > 150_u8
    ensure
      renderer.close
    end
  end
end
