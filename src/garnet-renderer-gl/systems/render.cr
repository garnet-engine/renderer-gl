require "garnet-scene"
require "garnet-renderer-gl"
require "garnet-platform-glfw"

# DEPRECATED: Submit drawings to `Scene::RenderQueue` and let `App::Rendering`
# (installed by `Garnet::App::Desktop`) render and present them. Kept for existing code.
class Garnet::OpenGL::Systems::Render < Garnet::System
  @scene = Garnet::Scene.new

  def initialize(@host : Garnet::Platform::GLFWHost, @renderer : Garnet::OpenGL::Renderer)
  end

  def update(entity, delta_time)
    return if @host.closed?
    width, height = @host.framebuffer_size
    return if width <= 0 || height <= 0
    view = Garnet::Math::Mat4.identity.translate(width/2_f32, height/2_f32)
    output = @renderer.render(@scene.extract(entity, view), Garnet::Graphics::RenderTarget.new(width, height))
    @renderer.present(output, width, height)
    @host.swap_buffers
  end
end
