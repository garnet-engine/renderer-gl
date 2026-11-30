require "garnet-ecs"
require "garnet-platform-glfw"

# DEPRECATED: Use `Garnet::App::Desktop` with `World#run` (`require "garnet-engine/desktop"`),
# which adds lifecycle, delta clamping, input, DPI scaling and teardown order.
# This minimal loop remains for existing code.
class Garnet::OpenGL::Loop
  property running : Bool = true

  def initialize(@world : Garnet::Entity | Garnet::World, @host : Garnet::Platform::GLFWHost)
  end

  def run(frame_limit : Int32? = nil)
    last = Time.instant
    frames = 0
    while @running && !@host.closed?
      @host.poll_events
      now = Time.instant
      seconds = (now - last).total_seconds.to_f32
      case world = @world
      when Garnet::World  then world.schedule.advance(seconds)
      when Garnet::Entity then world.update(seconds)
      end
      last = now
      frames += 1
      break if frame_limit && frames >= frame_limit
    end
  end
end
