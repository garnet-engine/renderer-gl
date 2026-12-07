module Garnet::OpenGL
  # Ring-buffered, non-stalling OpenGL GPU timer and rasterization counter
  # pool (`GL_TIME_ELAPSED`, `GL_SAMPLES_PASSED`, `GL_PRIMITIVES_GENERATED`).
  #
  # Desktop OpenGL 3.3+ supports `GL_TIME_ELAPSED` reliably even on macOS
  # Apple Silicon where `GL_TIMESTAMP` returns 0. Each scope records GPU
  # elapsed time plus optional shaded fragment count (for overdraw ratios) and
  # primitive count. Results resolve asynchronously 1–3 frames later via
  # `GL_QUERY_RESULT_AVAILABLE` so the pipeline never stalls.
  class GpuTimer
    FRAMES           =  3
    SCOPES_PER_FRAME = 64

    private record ScopeEntry,
      name : String,
      slot_index : Int32,
      count_fragments : Bool,
      submit_ns : Int64,
      has_timestamp : Bool

    private class FrameSlot
      getter entries = [] of ScopeEntry
      property used = 0
      property? pending = false

      def clear : Nil
        @entries.clear
        @used = 0
        @pending = false
      end
    end

    private struct QueryTriple
      getter time : ::GL::Query
      getter start_ts : ::GL::Query
      getter samples : ::GL::Query
      getter prims : ::GL::Query

      def initialize
        @time = ::GL::Query.new
        @start_ts = ::GL::Query.new
        @samples = ::GL::Query.new
        @prims = ::GL::Query.new
      end

      def delete : Nil
        @time.delete
        @start_ts.delete
        @samples.delete
        @prims.delete
      end
    end

    getter timings : Graphics::GPUTimings

    @slots : Array(FrameSlot)
    @queries : Array(QueryTriple)? = nil
    @current = 0
    @pending = Deque(Int32).new
    @active = false
    @in_scope = false
    @timestamp_supported : Bool? = nil
    @cal_cpu_ns : Int64 = 0_i64
    @cal_gpu_ns : Int64 = 0_i64
    @last_gpu_end_ns : Int64 = 0_i64

    TIME_TARGET      = ::GL::QueryTarget.new(::GL::Enums::QueryTarget::TIME_ELAPSED.value)
    SAMPLES_TARGET   = ::GL::QueryTarget.new(::GL::Enums::QueryTarget::SAMPLES_PASSED.value)
    PRIMS_TARGET     = ::GL::QueryTarget.new(::GL::Enums::QueryTarget::PRIMITIVES_GENERATED.value)
    TIMESTAMP_TARGET = ::GL::Enums::QueryCounterTarget::TIMESTAMP

    def initialize(@timings = Graphics::GPUTimings.new)
      @slots = Array.new(FRAMES) { FrameSlot.new }
    end

    def enabled? : Bool
      @timings.enabled?
    end

    # Calibrates OpenGL's hardware `GL_TIMESTAMP` clock against Crystal's
    # monotonic CPU clock when supported (returns false on macOS Apple Silicon
    # where `GL_TIMESTAMP` reports 0, falling back to queue-serialized submit times).
    private def calibrate_timestamps : Bool
      supported = @timestamp_supported
      if supported == false
        return false
      end
      gpu_now = 0_i64
      cpu_now = Crystal::System::Time.ticks.to_i64!
      ::GL::Context.current.get_integer64v(::GL::Enums::GetPName::TIMESTAMP, pointerof(gpu_now))
      if gpu_now > 0
        @cal_cpu_ns = cpu_now
        @cal_gpu_ns = gpu_now
        @timestamp_supported = true
        true
      else
        @timestamp_supported = false
        false
      end
    end

    # Times one non-overlapping GPU scope on the active GL context.
    # Nested calls pass straight through (OpenGL allows only one active
    # `GL_TIME_ELAPSED` query at a time).
    def scope(name : String, *, count_fragments : Bool = true, &)
      return yield if !@timings.enabled? || @in_scope
      slot = @slots[@current]
      return yield if slot.used >= SCOPES_PER_FRAME

      pool = ensure_queries
      qidx = @current * SCOPES_PER_FRAME + slot.used
      triple = pool[qidx]
      slot.used += 1
      @in_scope = true

      submit_ns = Crystal::System::Time.ticks.to_i64!
      use_ts = @timestamp_supported.nil? ? calibrate_timestamps : (@timestamp_supported == true)
      triple.start_ts.counter(TIMESTAMP_TARGET) if use_ts
      TIME_TARGET.begin_query(triple.time)
      # On macOS (AppleGL over Metal), GL_SAMPLES_PASSED / GL_PRIMITIVES_GENERATED
      # force a TBDR pipeline flush per pass (~2.5-4 ms of synthetic stall each),
      # inflating GPU timings and causing profiler-induced hitches. Keep only
      # GL_TIME_ELAPSED active on Darwin so measurements reflect real GPU cost.
      measure_fragments = {% if flag?(:darwin) %}false{% else %}count_fragments{% end %}
      if measure_fragments
        SAMPLES_TARGET.begin_query(triple.samples)
        PRIMS_TARGET.begin_query(triple.prims)
      end
      begin
        yield
      ensure
        if measure_fragments
          PRIMS_TARGET.end_query
          SAMPLES_TARGET.end_query
        end
        TIME_TARGET.end_query
        @in_scope = false
        slot.entries << ScopeEntry.new(name, qidx, measure_fragments, submit_ns, use_ts)
      end
    end

    # Closes the current frame's query slot and publishes any completed older
    # frames without waiting on the GPU.
    def end_frame : Nil
      unless @timings.enabled?
        if @active
          @active = false
          @pending.clear
          @slots.each(&.clear)
          @timings.clear
        end
        return
      end

      @active = true
      slot = @slots[@current]
      if slot.entries.empty?
        slot.clear
      else
        slot.pending = true
        @pending << @current
        @current = (@current + 1) % FRAMES
        if @slots[@current].pending?
          @pending.delete(@current)
        end
        @slots[@current].clear
      end

      while frame_idx = @pending.first?
        resolved = resolve_slot(frame_idx) || break
        @pending.shift
        @slots[frame_idx].clear
        @timings.publish(resolved) unless resolved.empty?
      end
    end

    def close : Nil
      @pending.clear
      @slots.each(&.clear)
      if pool = @queries
        pool.each(&.delete)
        @queries = nil
      end
      @timings.clear
    end

    private def ensure_queries : Array(QueryTriple)
      @queries ||= Array.new(FRAMES * SCOPES_PER_FRAME) { QueryTriple.new }
    end

    private def resolve_slot(frame_idx : Int32) : Array(Graphics::GPUPassTiming)?
      pool = @queries || return [] of Graphics::GPUPassTiming
      entries = @slots[frame_idx].entries
      return [] of Graphics::GPUPassTiming if entries.empty?

      last = entries.last
      avail = 0
      pool[last.slot_index].time.get_objectiv(::GL::Enums::QueryObjectParameterName::QUERY_RESULT_AVAILABLE, pointerof(avail))
      return nil if avail == 0

      calibrate_timestamps if @timestamp_supported == true
      result = Array(Graphics::GPUPassTiming).new(entries.size)
      entries.each do |entry|
        triple = pool[entry.slot_index]
        elapsed_ns = 0_u64
        triple.time.get_objectui64v(::GL::Enums::QueryObjectParameterName::QUERY_RESULT, pointerof(elapsed_ns))
        ms = elapsed_ns.to_f64 / 1_000_000.0
        start_ns = if entry.has_timestamp
                     gpu_ts = 0_u64
                     triple.start_ts.get_objectui64v(::GL::Enums::QueryObjectParameterName::QUERY_RESULT, pointerof(gpu_ts))
                     if gpu_ts > 0
                       @cal_cpu_ns + (gpu_ts.to_i64 - @cal_gpu_ns)
                     else
                       {entry.submit_ns, @last_gpu_end_ns}.max
                     end
                   else
                     {entry.submit_ns, @last_gpu_end_ns}.max
                   end
        @last_gpu_end_ns = {start_ns + elapsed_ns.to_i64, @last_gpu_end_ns}.max
        samples = nil.as(Int64?)
        prims = nil.as(Int64?)
        if entry.count_fragments
          sp = 0_u64
          pg = 0_u64
          triple.samples.get_objectui64v(::GL::Enums::QueryObjectParameterName::QUERY_RESULT, pointerof(sp))
          triple.prims.get_objectui64v(::GL::Enums::QueryObjectParameterName::QUERY_RESULT, pointerof(pg))
          samples = sp.to_i64
          prims = pg.to_i64
        end
        result << Graphics::GPUPassTiming.new(entry.name, ms, samples_passed: samples,
          primitives_generated: prims, start_ns: start_ns)
      end
      result
    end
  end
end
