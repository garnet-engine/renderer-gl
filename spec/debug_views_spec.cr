require "spec"
require "garnet-graphics-testing/vertex_shift"
require "garnet-platform-glfw"
require "../src/garnet-renderer-gl"

private alias DV = Garnet::Graphics

# A square in the XZ plane facing +Y, spanning *x0*..*x1* at height *y*.
private def up_plane(x0 : Float32, x1 : Float32, y : Float32 = 0_f32) : DV::Mesh3D
  DV::Mesh3D.new(
    DV::Stream(Float32).new([x0, y, -1_f32, x0, y, 1_f32, x1, y, -1_f32, x1, y, 1_f32]),
    DV::Stream(UInt32).new([0_u32, 1_u32, 2_u32, 2_u32, 1_u32, 3_u32]),
    uvs: DV::Stream(Float32).new([0_f32, 0_f32, 0_f32, 1_f32, 1_f32, 0_f32, 1_f32, 1_f32]),
    normals: DV::Stream(Float32).new([0_f32, 1_f32, 0_f32] * 4))
end

# An orthographic camera above the origin looking straight down, with -Z up
# on screen and the 2 × 2 square filling the 32 × 32 target.
private def top_down : Garnet::Math::Mat4
  eye = Garnet::Math::Vec3.new(0_f32, 5_f32, 0_f32)
  view = Garnet::Math::Mat4.look_at(eye, Garnet::Math::Vec3.new, Garnet::Math::Vec3.new(0_f32, 0_f32, -1_f32))
  Garnet::Math::Mat4.orthographic(2.5_f32, 2.5_f32, 0.1_f32, 10_f32) * view
end

private def render_view(renderer, draws : Array(DV::Draw3D), view : DV::DebugView3D) : DV::Image
  target = DV::RenderTarget.new(32, 32)
  environment = DV::Environment3D.new(
    lights: [DV::Light3D.directional(Garnet::Math::Vec3.new(0.3_f32, 1_f32, 0.2_f32))])
  frame = DV::Frame3D.new(draws, top_down, target, environment: environment,
    eye: Garnet::Math::Vec3.new(0_f32, 5_f32, 0_f32), debug_view: view)
  renderer.readback(renderer.render(frame))
end

private def rgba(image : DV::Image, x : Int32, y : Int32) : Array(Int32)
  start = y * image.row_stride + x * 4
  (0...4).map { |index| image.pixels[start + index].to_i32 }
end

private def covered(image : DV::Image) : Int32
  count = 0
  image.height.times do |y|
    image.width.times { |x| count += 1 if rgba(image, x, y)[3] > 0 }
  end
  count
end

describe "OpenGL debug views" do
  it "binds each custom vertex heightmap for camera depth and shadows" do
    entry = DV::Shaders::Mesh3D::MESH3D_VERTEX
    # The two otherwise identical meshes separate only when the vertex
    # shader receives the correct map for each draw.
    source = entry.glsl.sub("void main()", "void stockVertex()") + <<-GLSL
      uniform sampler2D garnet_sampler4;
      void main() {
          stockVertex();
          gl_Position.x += (textureLod(garnet_sampler4, vec2(0.5), 0.0).r - 0.5) * 1.5;
      }
      GLSL
    vertex = DV::Vertex3D.new(entry, glsl: source)
    pose = Garnet::Math::Mat4.identity.translate(-0.25_f32, 0.5_f32, -1_f32).scale(0.5_f32, 1_f32, 1_f32)
    draws = [0_u8, 255_u8].map do |red|
      image = DV::Image.new(1, 1, Bytes[red, 0, 0, 255], color_space: DV::ColorSpace::Linear)
      physical = DV::PhysicalMaterial3D.new(normal_map: DV::MaterialMap3D.new(DV::Texture.new(image)))
      DV::Draw3D.new(DV::Mesh3D::PLANE, pose, material: DV::Material3D.new(vertex: vertex, physical: physical))
    end
    camera = Garnet::Math::Mat4.orthographic(2_f32, 2_f32, 0.1_f32, 10_f32)
    depth = DV::Frame3D.new(draws, camera, DV::RenderTarget.new(32, 32)).depth_frame
    shadow = DV::Shadow3D.new(camera, DV::RenderTarget.new(32, 32), draws).frames.first
    Garnet::Platform::GLFWHost.open(32, 32, "Vertex texture", visible: false) do |_host|
      renderer = Garnet::OpenGL::Renderer.new
      begin
        {depth, shadow}.each do |frame|
          image = renderer.readback(renderer.render(frame))
          clear = rgba(image, 0, 0)
          [4, 16, 28].map { |x| rgba(image, x, 16) != clear }.should eq([true, false, true])
        end
      ensure
        renderer.close
      end
    end
  end

  it "keeps per-draw vertex offsets in debug and auxiliary passes" do
    Garnet::Platform::GLFWHost.open(32, 32, "Vertex shift", visible: false) do |_host|
      renderer = Garnet::OpenGL::Renderer.new
      begin
        Garnet::Graphics::Testing.vertex_shift_frames.each do |pass, frame|
          image = renderer.readback(renderer.render(frame))
          pixels = image.pixels.to_a
          clear = pixels[0, 4]
          covered = [4, 16, 28].map { |x| pixels[16 * image.row_stride + x * 4, 4] != clear }
          covered.should eq([true, false, true]), "#{pass} coverage was #{covered}"
        end
      ensure
        renderer.close
      end
    end
  end

  it "keeps the element buffer bound when another mesh streams into the same slab" do
    Garnet::Platform::GLFWHost.open(32, 32, "Streamed neighbors", visible: false) do |_host|
      renderer = Garnet::OpenGL::Renderer.new
      begin
        left = DV::Draw3D.new(up_plane(-1_f32, 0_f32), Garnet::Math::Mat4.identity, Garnet::Color.new(1_f32, 0_f32, 0_f32, 1_f32))
        right = DV::Draw3D.new(up_plane(0_f32, 1_f32), Garnet::Math::Mat4.identity, Garnet::Color.new(0_f32, 1_f32, 0_f32, 1_f32))
        render_view(renderer, [left], :albedo)
        # The first frame adds a new index stream beside a resident one.
        # The next frame should reuse both slices without uploading.
        2.times do
          image = render_view(renderer, [left, right], :albedo)
          rgba(image, 8, 16).should eq([255, 0, 0, 255])
          rgba(image, 24, 16).should eq([0, 255, 0, 255])
        end
      ensure
        renderer.close
      end
    end
  end

  it "renders every debug view of a lit scene" do
    Garnet::Platform::GLFWHost.open(32, 32, "Debug views", visible: false) do |_host|
      renderer = Garnet::OpenGL::Renderer.new
      begin
        material = DV::Material3D.new(tint: Garnet::Color.new(0.8_f32, 0.4_f32, 0.2_f32, 1_f32))
        draws = [DV::Draw3D.new(up_plane(-1_f32, 1_f32), material: material)]
        DV::DebugView3D.each do |view|
          image = render_view(renderer, draws, view)
          {view, covered(image) > 0}.should eq({view, true})
          center = rgba(image, 16, 16)
          {view, center[3] > 0}.should eq({view, true}) unless view.wireframe?
          if view.albedo?
            # The unlit tint, premultiplied and opaque: (0.8, 0.4, 0.2).
            center[0].should be > center[1]
            center[1].should be > center[2]
          end
        end
      ensure
        renderer.close
      end
    end
  end

  it "colors an up-facing plane's normals green-dominant" do
    Garnet::Platform::GLFWHost.open(32, 32, "Normals view", visible: false) do |_host|
      renderer = Garnet::OpenGL::Renderer.new
      begin
        draws = [DV::Draw3D.new(up_plane(-1_f32, 1_f32), Garnet::Math::Mat4.identity, Garnet::Color::WHITE)]
        red, green, blue, alpha = rgba(render_view(renderer, draws, :normals), 16, 16)
        # normal * 0.5 + 0.5 for (0, 1, 0) is (0.5, 1, 0.5).
        red.should be_close(128, 3)
        green.should eq(255)
        blue.should be_close(128, 3)
        alpha.should eq(255)
      ensure
        renderer.close
      end
    end
  end

  it "adds overlapping surfaces in the overdraw view" do
    Garnet::Platform::GLFWHost.open(32, 32, "Overdraw view", visible: false) do |_host|
      renderer = Garnet::OpenGL::Renderer.new
      begin
        red = Garnet::Color.new(1_f32, 0_f32, 0_f32, 1_f32)
        green = Garnet::Color.new(0_f32, 1_f32, 0_f32, 1_f32)
        draws = [DV::Draw3D.new(up_plane(-1_f32, 0.5_f32), Garnet::Math::Mat4.identity, red),
                 DV::Draw3D.new(up_plane(-0.5_f32, 1_f32, 0.5_f32), Garnet::Math::Mat4.identity, green)]
        image = render_view(renderer, draws, :overdraw)
        single = rgba(image, 4, 16)
        double = rgba(image, 16, 16)
        single[0].should be > 0
        double[0].should be > single[0]
        double[1].should be > single[1]
        double[3].should be > single[3]
        # Views other than Overdraw keep depth testing: the nearer green quad
        # hides the red one where they overlap.
        albedo = render_view(renderer, draws, :albedo)
        rgba(albedo, 16, 16).should eq(rgba(albedo, 28, 16))
        rgba(albedo, 16, 16)[1].should be > rgba(albedo, 16, 16)[0]
      ensure
        renderer.close
      end
    end
  end

  it "draws triangle edges in the wireframe view on desktop GL" do
    Garnet::Platform::GLFWHost.open(32, 32, "Wireframe view", visible: false) do |_host|
      renderer = Garnet::OpenGL::Renderer.new
      begin
        draws = [DV::Draw3D.new(up_plane(-1_f32, 1_f32), Garnet::Math::Mat4.identity, Garnet::Color::WHITE)]
        wireframe = render_view(renderer, draws, :wireframe)
        solid = render_view(renderer, draws, :albedo)
        solid_count = covered(solid)
        lines = covered(wireframe)
        if renderer.profile.gles?
          lines.should eq(solid_count)
        else
          lines.should be > 0
          lines.should be < solid_count // 2
          wireframe.pixels.should_not eq(solid.pixels)
        end
        # The polygon mode is restored: a Lit frame afterwards is solid.
        covered(render_view(renderer, draws, :lit)).should eq(solid_count)
      ensure
        renderer.close
      end
    end
  end

  it "reports GPU timings on desktop OpenGL" do
    Garnet::Platform::GLFWHost.open(8, 8, "GPU timings", visible: false) do |_host|
      renderer = Garnet::OpenGL::Renderer.new
      begin
        timings = renderer.gpu_timings.should_not be_nil
        timings.enabled?.should be_false
      ensure
        renderer.close
      end
    end
  end
end
