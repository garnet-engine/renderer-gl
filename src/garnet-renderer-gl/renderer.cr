require "garnet-graphics"
require "gl/profile"
require "weak_ref"

module Garnet::OpenGL
  # Whether the renderer checks `glGetError` and framebuffer completeness as it
  # goes. Both force a synchronous round trip to the GPU process in WebGL,
  # where they cost more than the frame's draws (14% of a web frame for
  # glGetError alone), so web builds skip them unless GARNET_GL_CHECK is set.
  # WebGL still reports errors in the browser console.
  CHECK_ERRORS = {{ !flag?(:wasm32) }} || !ENV["GARNET_GL_CHECK"]?.nil?

  class Device
    getter? closed = false

    def close
      @closed = true
    end
  end

  class NativeTexture
    getter device : Device
    getter handle : ::GL::Texture
    getter info : Graphics::ImageInfo
    getter? bottom_up : Bool
    # Number of mip levels allocated: 1, or the full chain for textures
    # created with `mipmaps: true`.
    getter levels : Int32
    # :nodoc:
    # The `Graphics::StreamingTexture` revision this texture holds.
    property stream_revision = 0_u64

    def initialize(@device, @handle, @info, @bottom_up = false, @levels = 1)
    end
  end

  class TextureSource < Graphics::NativeTextureSource
    getter native : NativeTexture

    def initialize(@native)
    end
  end

  private class DynamicTextureSource < TextureSource
  end

  # OpenGL 3.3 core baseline. Caller owns a current context on this owner thread
  # for the entire lifetime. Owns GL state; do not interleave unmanaged GL calls.
  class Renderer
    include Graphics::DynamicTextures(DynamicTextureSource)
    include Graphics::DrawingRenderer
    include Graphics::ResidentCache

    private def maintain_render_storage : Nil
      trim_resident_storage
    end

    private def finish_cache_release : Nil
      @context.finish
      flush_deferred_slab_frees
      nil
    end

    private def discard_cached_buffer(handle : BufferSlice) : Nil
      handle.release
      nil
    end

    # `perform_releases` calls `finish_cache_release` (glFinish) first.
    private def release_cached_texture(native : NativeTexture) : Nil
      native.handle.delete
      nil
    end

    private SLAB_SIZE      = 4 * 1024 * 1024
    private SLAB_MAX_ALLOC = 512 * 1024

    # Shared GPU buffer sub-allocator for small vertex and index streams.
    # Packs many tiny 2D/3D streams into 1 MiB slabs so drivers that back each
    # GL buffer with a page-aligned shared-memory mapping do not bloat memory.
    private class BufferSlab
      getter buffer : ::GL::Buffer
      getter target : ::GL::Buffer::Target
      getter capacity : Int32
      @free : Array(Tuple(Int32, Int32))
      @used = 0

      def initialize(@target : ::GL::Buffer::Target, @capacity : Int32)
        @buffer = ::GL::Buffer.new
        @buffer.bind(@target) do |_, bound|
          LibGL.buffer_data(bound, LibC::SSizeT.new(@capacity), Pointer(Void).null, LibGL::DYNAMIC_DRAW)
        end
        @free = [{0, @capacity}]
      end

      def alloc(size : Int32) : Int32?
        aligned = (size + 15) & ~15
        @free.each_with_index do |(offset, avail), idx|
          next if avail < aligned
          if avail == aligned
            @free.delete_at(idx)
          else
            @free[idx] = {offset + aligned, avail - aligned}
          end
          @used += aligned
          return offset
        end
        nil
      end

      def free(offset : Int32, size : Int32) : Nil
        aligned = (size + 15) & ~15
        @used -= aligned
        insert_at = @free.index { |entry| entry[0] > offset } || @free.size
        @free.insert(insert_at, {offset, aligned})
        if insert_at + 1 < @free.size
          cur = @free[insert_at]
          nxt = @free[insert_at + 1]
          if cur[0] + cur[1] == nxt[0]
            @free[insert_at] = {cur[0], cur[1] + nxt[1]}
            @free.delete_at(insert_at + 1)
          end
        end
        if insert_at > 0
          prev = @free[insert_at - 1]
          cur = @free[insert_at]
          if prev[0] + prev[1] == cur[0]
            @free[insert_at - 1] = {prev[0], prev[1] + cur[1]}
            @free.delete_at(insert_at)
          end
        end
      end

      def empty? : Bool
        @used == 0
      end

      def delete : Nil
        @buffer.delete
      end
    end

    private struct BufferSlice
      getter buffer : ::GL::Buffer
      getter offset : Int32
      getter size : Int32
      getter slab : BufferSlab?

      def initialize(@buffer, @offset = 0, @size = 0, @slab = nil)
      end

      def release : Nil
        if s = @slab
          s.free(@offset, @size)
        else
          @buffer.delete
        end
      end
    end

    private class CacheEntry(T)
      getter source : WeakRef(T)
      getter handle : BufferSlice

      def initialize(value : T, @handle)
        @source = WeakRef(T).new(value)
      end
    end

    private class TextureEntry
      getter source : WeakRef(Graphics::TextureResource)
      getter native : NativeTexture

      def initialize(resource : Graphics::TextureResource, @native)
        @source = WeakRef.new(resource)
      end
    end

    getter profile : ::GL::Profile
    @device = Device.new
    @textures = {} of UInt64 => TextureEntry

    @floats = {} of UInt64 => CacheEntry(Graphics::Stream(Float32))
    @indices = {} of UInt64 => CacheEntry(Graphics::Stream(UInt32))
    @float_slabs = [] of BufferSlab
    @index_slabs = [] of BufferSlab
    @deferred_slab_frees = [] of BufferSlice
    @program : ::GL::Program
    @uniforms = {} of String => Int32
    @vao : ::GL::VertexArray
    @context : ::GL::Context
    @closed = false
    @max_anisotropy = 1_f32
    @max_texture_size = 0
    @max_renderbuffer_size = 0
    @owner = Thread.current
    @frame_targets : Graphics::TransientTargets?
    @borrowing_targets = false

    # Color outputs produced in the block may be overwritten by subsequent
    # frames. Present, composite or read them before returning from the block.
    # Outside this scope every render continues to produce a retained image.
    def with_frame_targets(&)
      check
      pool = @frame_targets ||= Graphics::TransientTargets.new(->(image : Graphics::Texture) { destroy_transient(image) })
      mark = pool.checkpoint
      previous = @borrowing_targets
      @borrowing_targets = true
      begin
        render_scope { yield }
      ensure
        @borrowing_targets = previous
        pool.release_since(mark)
      end
    end

    private def frame_output(target : Graphics::RenderTarget, &paint : Graphics::Texture? -> Graphics::Texture)
      pool = @frame_targets
      return paint.call(nil) unless @borrowing_targets && pool
      created = false
      output = pool.acquire(target) do
        created = true
        paint.call(nil)
      end
      created ? output : paint.call(output)
    end

    VERTEX = <<-GLSL
      #version 330 core
      layout(location=0) in vec2 position;
      layout(location=1) in vec2 uv;
      uniform mat4 transform;
      uniform vec4 region;
      uniform bool rotated;
      out vec2 texcoord;
      out vec2 maskcoord;
      out vec2 paintcoord;
      uniform sampler2D vertexTint;
      uniform bool hasVertexTint;
      out vec4 lightColor;
      out vec3 darkColor;
      void main() {
        lightColor = vec4(1.0);
        darkColor = vec3(0.0);
        if (hasVertexTint) {
          ivec2 size = textureSize(vertexTint, 0);
          ivec2 at = ivec2(gl_VertexID % size.x, gl_VertexID / size.x);
          lightColor = texelFetch(vertexTint, at, 0);
          darkColor = texelFetch(vertexTint, at + ivec2(0, size.y / 2), 0).rgb;
        }
        maskcoord = uv;
        paintcoord = position;
        vec2 local = rotated ? vec2(1.0-uv.y, uv.x) : uv;
        texcoord = region.xy + local * region.zw;
        gl_Position = transform * vec4(position, 0.0, 1.0);
      }
      GLSL
    FRAGMENT = <<-GLSL
      #version 330 core
      uniform sampler2D image;
      uniform vec4 region;
      uniform bool rotated;
      uniform vec4 tint;
      uniform bool premultiplied;
      uniform bool bottomUp;
      in vec2 texcoord;
      in vec2 maskcoord;
      in vec2 paintcoord;
      in vec4 lightColor;
      in vec3 darkColor;
      uniform vec4 g[35];
      uniform sampler2D maskImage;
      uniform int maskMode;
      uniform bool maskBottomUp;
      uniform bool maskPremultiplied;
      uniform bool encodeOutput;
      out vec4 color;
      float patternAddress(float index, float size, float mode) {
        if (mode == 1.0) return index-size*floor(index/size);
        if (mode == 2.0) {
          float r = index-2.0*size*floor(index/(2.0*size));
          return r < size ? r : 2.0*size-1.0-r;
        }
        return clamp(index,0.0,size-1.0);
      }
      vec4 patternTap(vec2 index) {
        vec2 size = g[27].xy;
        if ((g[24].z == 3.0 && (index.x < 0.0 || index.x >= size.x)) ||
            (g[24].w == 3.0 && (index.y < 0.0 || index.y >= size.y))) return vec4(0.0);
        index = vec2(patternAddress(index.x,size.x,g[24].z),patternAddress(index.y,size.y,g[24].w));
        index -= g[27].zw;
        vec2 packedSize = region.zw*g[28].xy;
        vec2 contentSize = rotated ? packedSize.yx : packedSize;
        if (any(lessThan(index,vec2(0.0))) || any(greaterThanEqual(index,contentSize))) return vec4(0.0);
        if (rotated) index = vec2(packedSize.x-1.0-index.y,index.x);
        index += region.xy*g[28].xy;
        if (bottomUp) index.y = g[28].y-1.0-index.y;
        vec4 value = texelFetch(image,ivec2(round(index)),0);
        if (!premultiplied) value.rgb *= value.a;
        return value;
      }
      vec4 patternColor(vec2 local) {
        vec2 q = vec2(dot(g[25].xyz,vec3(local,1.0)),dot(g[26].xyz,vec3(local,1.0)));
        q = q/g[24].xy*g[27].xy;
        if (g[28].w == 0.0) return patternTap(floor(q));
        vec2 base = floor(q-0.5);
        vec2 f = q-0.5-base;
        return mix(mix(patternTap(base),patternTap(base+vec2(1.0,0.0)),f.x),
                   mix(patternTap(base+vec2(0.0,1.0)),patternTap(base+vec2(1.0,1.0)),f.x),f.y);
      }

      float gradientEncode(float c) { return c <= 0.0031308 ? 12.92*c : 1.055*pow(c,1.0/2.4)-0.055; }
      float gradientDecode(float c) { return c <= 0.04045 ? c/12.92 : pow((c+0.055)/1.055,2.4); }
      vec4 gradientStop(vec4 c, float mode) {
        if (mode == 0.0) c.rgb *= c.a;
        if (mode == 2.0) c.rgb = vec3(gradientEncode(c.r),gradientEncode(c.g),gradientEncode(c.b));
        return c;
      }
      vec4 gradientOutput(vec4 c, float mode) {
        if (mode == 2.0) c.rgb = vec3(gradientDecode(c.r),gradientDecode(c.g),gradientDecode(c.b));
        if (mode != 0.0) c.rgb *= c.a;
        return c;
      }

      vec4 gradientColor(vec2 local) {
        vec2 q = vec2(dot(g[2].xyz,vec3(local,1.0)),dot(g[3].xyz,vec3(local,1.0)));
        vec2 v = g[1].zw-g[1].xy;
        float t = g[0].x == 1.0 ? dot(q-g[1].xy,v)/dot(v,v) : length(q-g[1].xy)/g[1].z;
        if (g[0].x == 3.0) {
          vec2 origin = vec2(g[2].w,g[3].w);
          vec2 delta = g[1].xy-origin;
          vec2 p = q-origin;
          float r = g[1].w, dr = g[1].z-r;
          float scale = max(max(length(delta),length(p)),max(r,abs(dr)));
          delta /= scale; p /= scale; r /= scale; dr /= scale;
          float a = dot(delta,delta)-dr*dr;
          float b = -2.0*(dot(p,delta)+r*dr);
          float c0 = dot(p,p)-r*r;
          if (abs(a) < 0.000001) {
            if (abs(b) < 0.000001) {
              if (abs(c0) > 0.000001) return vec4(0.0);
              t = 0.0;
            } else t = -c0/b;
            if (r+t*dr < 0.0) return vec4(0.0);
          } else {
            float d = b*b-4.0*a*c0;
            if (d < 0.0) return vec4(0.0);
            float root = -0.5*(b+(b >= 0.0 ? sqrt(d) : -sqrt(d)));
            float t0 = root/a;
            float t1 = root == 0.0 ? t0 : c0/root;
            bool valid0 = r+t0*dr >= 0.0, valid1 = r+t1*dr >= 0.0;
            if (!valid0 && !valid1) return vec4(0.0);
            t = valid0 && valid1 ? max(t0,t1) : (valid0 ? t0 : t1);
          }
        }
        if (g[0].y == 1.0) t = t-floor(t);
        if (g[0].y == 2.0) { t = t-2.0*floor(t/2.0); t = 1.0-abs(t-1.0); }
        int count = int(g[0].z);
        vec4 previous = gradientStop(g[4],g[0].w);
        float start = g[20].x;
        if (t < start) return gradientOutput(previous,g[0].w);
        for (int i=1; i<16; i++) {
          if (i >= count) break;
          float end = g[20+i/4][i%4];
          vec4 nextColor = gradientStop(g[4+i],g[0].w);
          if (t < end) return gradientOutput(mix(previous,nextColor,(t-start)/(end-start)),g[0].w);
          previous = nextColor;
          start = end;
        }
        return gradientOutput(previous,g[0].w);
      }


            float blendChannel(float b, float s, float mode) {
      if (mode == 1.0) return b*s;
      if (mode == 2.0) return b+s-b*s;
      if (mode == 3.0) return b <= 0.5 ? 2.0*b*s : 1.0-2.0*(1.0-b)*(1.0-s);
      if (mode == 4.0) return min(b,s);
      if (mode == 5.0) return max(b,s);
      if (mode == 6.0) return b == 0.0 ? 0.0 : (s == 1.0 ? 1.0 : min(1.0,b/(1.0-s)));
      if (mode == 7.0) return b == 1.0 ? 1.0 : (s == 0.0 ? 0.0 : 1.0-min(1.0,(1.0-b)/s));
      if (mode == 8.0) return s <= 0.5 ? 2.0*b*s : 1.0-2.0*(1.0-b)*(1.0-s);
      if (mode == 9.0) {
      float d = b <= 0.25 ? ((16.0*b-12.0)*b+4.0)*b : sqrt(b);
      return s <= 0.5 ? b-(1.0-2.0*s)*b*(1.0-b) : b+(2.0*s-1.0)*(d-b);
      }
      if (mode == 10.0) return abs(b-s);
      if (mode == 11.0) return b+s-2.0*b*s;
      return s;
      }
      float blendLum(vec3 c) { return dot(c,vec3(0.3,0.59,0.11)); }
      float blendSat(vec3 c) { return max(c.r,max(c.g,c.b))-min(c.r,min(c.g,c.b)); }
      vec3 blendSetLum(vec3 c, float l) {
      c += l-blendLum(c);
      float n = min(c.r,min(c.g,c.b)), x = max(c.r,max(c.g,c.b));
      if (n < 0.0) c = l+(c-l)*l/(l-n);
      if (x > 1.0) c = l+(c-l)*(1.0-l)/(x-l);
      return c;
      }
      vec3 blendSetSat(vec3 c, float s) {
      float n = min(c.r,min(c.g,c.b));
      float d = blendSat(c);
      return d > 0.0 ? (c-n)*s/d : vec3(0.0);
      }
      vec4 blendColors(vec4 source, vec4 backdrop, float mode) {
        if (mode == 16.0) return min(source+backdrop,vec4(1.0));
      vec3 s = source.a > 0.0 ? clamp(source.rgb/source.a,0.0,1.0) : vec3(0.0);
      vec3 b = backdrop.a > 0.0 ? clamp(backdrop.rgb/backdrop.a,0.0,1.0) : vec3(0.0);
      vec3 blended = vec3(blendChannel(b.r,s.r,mode),blendChannel(b.g,s.g,mode),blendChannel(b.b,s.b,mode));
      if (mode == 12.0) blended = blendSetLum(blendSetSat(s,blendSat(b)),blendLum(b));
      if (mode == 13.0) blended = blendSetLum(blendSetSat(b,blendSat(s)),blendLum(b));
      if (mode == 14.0) blended = blendSetLum(s,blendLum(b));
      if (mode == 15.0) blended = blendSetLum(b,blendLum(s));
      return vec4((1.0-source.a)*backdrop.rgb+(1.0-backdrop.a)*source.rgb+source.a*backdrop.a*blended,
      source.a+backdrop.a*(1.0-source.a));
      }

      vec4 effectColor(vec4 c, vec2 uv) {
      if (g[29].x == 5.0) {
      if (c.a <= 0.0) return vec4(0.0);
      vec3 exposed = max(c.rgb / c.a, vec3(0.0)) * g[29].y;
      vec3 mapped;
      if (g[29].z > 1.5) {
      mapped = clamp((exposed * (2.51 * exposed + 0.03)) / (exposed * (2.43 * exposed + 0.59) + 0.14), 0.0, 1.0);
      } else if (g[29].z > 0.5) {
      float luma = dot(exposed, vec3(0.2126, 0.7152, 0.0722));
      float mappedLuma = luma / (1.0 + luma * 0.55);
      mapped = clamp(exposed * (mappedLuma / max(luma, 1e-5)), 0.0, 1.0);
      } else {
      mapped = 1.0 - 1.0 / (1.0 + exposed);
      }
      return vec4(c.a * mapped, c.a);
      }
      if (g[29].x == 3.0 || g[29].x == 4.0) {
      vec4 b = texture(maskImage,vec2(uv.x,maskBottomUp ? 1.0-uv.y : uv.y));
      if (!maskPremultiplied) b.rgb *= b.a;
      if (g[29].x == 3.0) return blendColors(c,b,g[29].y);
      if (c.a <= 0.0) return b;
      vec2 displacement = 2.0*c.rg/c.a-1.0;
      vec2 at = uv + displacement.x*g[29].yz + displacement.y*vec2(g[29].w,g[30].x);
      vec4 shifted = texture(maskImage,vec2(at.x,maskBottomUp ? 1.0-at.y : at.y));
      if (!maskPremultiplied) shifted.rgb *= shifted.a;
      return mix(b,shifted,c.a);
      }
      if (g[29].x == 1.0) {
      vec4 straight = vec4(c.a > 0.0 ? c.rgb/c.a : vec3(0.0),c.a);
      vec4 result = vec4(0.0);
      for (int row=0; row<4; row++) {
      for (int column=0; column<5; column++) {
      int index = row*5+column;
      result[row] += g[30+index/4][index%4]*(column == 4 ? 1.0 : straight[column]);
      }
      }
      result = clamp(result,0.0,1.0);
      return vec4(result.rgb*result.a,result.a);
      }
      if (g[29].x == 2.0 && g[29].y > 0.0) {
      float sigma = g[29].y;
      int radius = int(ceil(3.0*sigma));
      vec2 size = vec2(textureSize(image,0));
      vec2 direction = g[29].z == 1.0 ? vec2(1.0/size.x,0.0) : vec2(0.0,1.0/size.y);
      vec4 result = vec4(0.0);
      float total = 0.0;
      for (int i=-radius; i<=radius; i++) {
      float weight = exp(-0.5*(float(i)/sigma)*(float(i)/sigma));
      vec2 at = uv+direction*float(i);
      total += weight;
      if (at.x < 0.0 || at.y < 0.0 || at.x > 1.0 || at.y > 1.0) continue;
      vec4 tap = texture(image,vec2(at.x,bottomUp ? 1.0-at.y : at.y));
      if (!premultiplied) tap.rgb *= tap.a;
      result += tap*weight;
      }
      return result/total;
      }
      if (g[29].x == 6.0) {
      vec2 px = 1.0/vec2(textureSize(image,0));
      vec3 weights = vec3(0.299,0.587,0.114);
      float nw = dot(texture(image,vec2(uv.x-px.x,bottomUp ? 1.0-(uv.y-px.y) : uv.y-px.y)).rgb,weights);
      float ne = dot(texture(image,vec2(uv.x+px.x,bottomUp ? 1.0-(uv.y-px.y) : uv.y-px.y)).rgb,weights);
      float sw = dot(texture(image,vec2(uv.x-px.x,bottomUp ? 1.0-(uv.y+px.y) : uv.y+px.y)).rgb,weights);
      float se = dot(texture(image,vec2(uv.x+px.x,bottomUp ? 1.0-(uv.y+px.y) : uv.y+px.y)).rgb,weights);
      float m = dot(c.rgb,weights);
      float low = min(m,min(min(nw,ne),min(sw,se)));
      float high = max(m,max(max(nw,ne),max(sw,se)));
      vec2 dir = vec2(-((nw+ne)-(sw+se)),(nw+sw)-(ne+se));
      float reduce = max((nw+ne+sw+se)*(0.25*0.125),1.0/128.0);
      float scale = 1.0/(min(abs(dir.x),abs(dir.y))+reduce);
      dir = clamp(dir*scale,vec2(-8.0),vec2(8.0))*px;
      vec2 a1 = uv+dir*(1.0/3.0-0.5), a2 = uv+dir*(2.0/3.0-0.5), b1 = uv-dir*0.5, b2 = uv+dir*0.5;
      vec4 a = 0.5*(texture(image,vec2(a1.x,bottomUp ? 1.0-a1.y : a1.y))+texture(image,vec2(a2.x,bottomUp ? 1.0-a2.y : a2.y)));
      vec4 b = a*0.5+0.25*(texture(image,vec2(b1.x,bottomUp ? 1.0-b1.y : b1.y))+texture(image,vec2(b2.x,bottomUp ? 1.0-b2.y : b2.y)));
      float lb = dot(b.rgb,weights);
      return (lb < low || lb > high) ? a : b;
      }
      if (g[29].x == 7.0) {
      vec3 straight = c.a > 0.0 ? max(c.rgb / c.a, vec3(0.0)) : vec3(0.0);
      float luma = dot(straight, vec3(0.2126, 0.7152, 0.0722));
      float threshold = g[29].y;
      float knee = g[29].z;
      float soft = clamp(luma - threshold + knee, 0.0, 2.0 * knee);
      soft = knee > 0.0 ? (soft * soft) / (4.0 * knee + 1e-5) : 0.0;
      float contribution = max(soft, luma - threshold);
      float scale = luma > 1e-5 ? contribution / luma : 0.0;
      return vec4(straight * scale * c.a, c.a);
      }
      if (g[29].x == 8.0) {
      vec4 b = texture(maskImage, vec2(uv.x, maskBottomUp ? 1.0-uv.y : uv.y));
      if (!maskPremultiplied) b.rgb *= b.a;
      vec3 added = max(b.rgb, vec3(0.0)) * g[29].y;
      float peak = clamp(max(added.r, max(added.g, added.b)), 0.0, 1.0);
      return vec4(c.rgb + added, max(c.a, peak));
      }
      if (g[29].x == 9.0) {
      float focusDist = g[29].y, focusRange = g[29].z, nearP = g[29].w;
      float farP = g[30].x, nearRad = g[30].y, farRad = g[30].z, ortho = g[30].w;
      vec2 texSize = vec2(textureSize(image, 0));
      ivec2 dSize = textureSize(maskImage, 0);
      vec2 dUv0 = vec2(uv.x, maskBottomUp ? 1.0 - uv.y : uv.y);
      vec3 dEnc0 = texelFetch(maskImage, clamp(ivec2(floor(dUv0 * vec2(dSize))), ivec2(0), dSize - 1), 0).rgb;
      float raw0 = dot(dEnc0, vec3(1.0, 1.0 / 255.0, 1.0 / 65025.0));
      float centerDepth = ortho > 0.5 ? (nearP + raw0 * (farP - nearP)) : (nearP * farP) / max(farP - raw0 * (farP - nearP), 1e-6);
      float delta0 = centerDepth - focusDist;
      float t0 = clamp(abs(delta0) / focusRange, 0.0, 1.0);
      float m0 = t0 * t0 * (3.0 - 2.0 * t0);
      float centerCoC = delta0 < 0.0 ? -m0 * nearRad : m0 * farRad;
      float centerRadius = abs(centerCoC);
      float gatherRadius = max(centerRadius, nearRad);
      if (gatherRadius < 0.25) return c;
      vec4 bgColor = c;
      float bgWeight = 1.0;
      vec4 fgColor = vec4(0.0);
      float fgWeight = 0.0;
      float fgCoverage = 0.0;
      float depthEps = max(0.01 * centerDepth, 0.001);
      for (int i = 0; i < 32; i++) {
      float dist = sqrt((float(i) + 0.5) / 32.0) * gatherRadius;
      float angle = float(i) * 2.39996323;
      vec2 sampleUV = clamp(uv + vec2(cos(angle), sin(angle)) * (dist / texSize), vec2(0.0), vec2(1.0));
      vec2 dUv = vec2(sampleUV.x, maskBottomUp ? 1.0 - sampleUV.y : sampleUV.y);
      vec3 dEnc = texelFetch(maskImage, clamp(ivec2(floor(dUv * vec2(dSize))), ivec2(0), dSize - 1), 0).rgb;
      float raw = dot(dEnc, vec3(1.0, 1.0 / 255.0, 1.0 / 65025.0));
      float sampleDepth = ortho > 0.5 ? (nearP + raw * (farP - nearP)) : (nearP * farP) / max(farP - raw * (farP - nearP), 1e-6);
      float delta = sampleDepth - focusDist;
      float ts = clamp(abs(delta) / focusRange, 0.0, 1.0);
      float ms = ts * ts * (3.0 - 2.0 * ts);
      float sampleCoC = delta < 0.0 ? -ms * nearRad : ms * farRad;
      float sampleRadius = abs(sampleCoC);
      vec4 tap = texture(image, vec2(sampleUV.x, bottomUp ? 1.0 - sampleUV.y : sampleUV.y));
      if (!premultiplied) tap.rgb *= tap.a;
      if (sampleDepth < centerDepth - depthEps) {
      if (sampleCoC < 0.0) {
      float fw = smoothstep(dist - 0.5, dist + 0.5, sampleRadius);
      if (fw > 0.0) {
      float norm = (gatherRadius * gatherRadius) / max(sampleRadius * sampleRadius, 1.0);
      fgColor += tap * fw;
      fgWeight += fw;
      fgCoverage += fw * norm / 32.0;
      }
      } else {
      float w = smoothstep(dist - 0.5, dist + 0.5, sampleRadius);
      bgColor += tap * w;
      bgWeight += w;
      }
      } else {
      float effective = min(sampleRadius, centerRadius);
      float w = smoothstep(dist - 0.5, dist + 0.5, effective);
      bgColor += tap * w;
      bgWeight += w;
      }
      }
      vec4 bg = bgColor / bgWeight;
      if (fgWeight > 0.0) {
      return mix(bg, fgColor / fgWeight, clamp(fgCoverage, 0.0, 1.0));
      }
      return bg;
      }
      if (g[29].x == 10.0) {
      float intensity = g[29].z;
      if (intensity <= 0.0 || c.a <= 0.0) return c;
      float size = g[29].y;
      vec3 straight = clamp(c.rgb / c.a, 0.0, 1.0);
      vec3 coord = g[29].w > 0.5
        ? vec3(gradientEncode(straight.r), gradientEncode(straight.g), gradientEncode(straight.b))
        : straight;
      float maxIdx = size - 1.0;
      float blue = coord.b * maxIdx;
      float slice0 = floor(blue);
      float slice1 = min(slice0 + 1.0, maxIdx);
      float frac = blue - slice0;
      float uBase = (0.5 + coord.r * maxIdx) / (size * size);
      float v = (0.5 + coord.g * maxIdx) / size;
      if (maskBottomUp) v = 1.0 - v;
      vec3 tap0 = texture(maskImage, vec2(slice0 / size + uBase, v)).rgb;
      vec3 tap1 = texture(maskImage, vec2(slice1 / size + uBase, v)).rgb;
      vec3 graded = mix(tap0, tap1, frac);
      return vec4(mix(straight, graded, intensity) * c.a, c.a);
      }
      if (g[29].x == 11.0) {
      if (c.a <= 0.0) return c;
      vec2 p = (uv - 0.5) * 2.0;
      p.x *= g[29].w;
      float vig = smoothstep(1.0 - g[29].z, 1.45, length(p)) * g[29].y;
      vec3 straight = c.rgb / c.a;
      return vec4(mix(straight, g[30].rgb, clamp(vig, 0.0, 1.0)) * c.a, c.a);
      }
      return c;
      }

      void main() {
        vec4 sampleColor = texture(image, vec2(texcoord.x, bottomUp ? 1.0-texcoord.y : texcoord.y));
        if (!premultiplied) sampleColor.rgb *= sampleColor.a;
        sampleColor = effectColor(sampleColor,texcoord);
        if (g[28].z != 0.0) sampleColor = patternColor(paintcoord);
        if (g[0].x != 0.0) sampleColor *= gradientColor(paintcoord);
        float coverage = 1.0;
        if (maskMode != 0) {
          vec4 m = texture(maskImage, vec2(maskcoord.x, maskBottomUp ? 1.0-maskcoord.y : maskcoord.y));
          if (!maskPremultiplied) m.rgb *= m.a;
          coverage = (maskMode == 2 || maskMode == 4) ? dot(m.rgb,vec3(0.2126,0.7152,0.0722)) : m.a;
          if (maskMode == 5 || maskMode == 6) {
          vec3 straight = m.a > 0.0 ? clamp(m.rgb/m.a,0.0,1.0) : vec3(0.0);
          vec3 encoded = vec3(gradientEncode(straight.r),gradientEncode(straight.g),gradientEncode(straight.b));
          coverage = dot(encoded,vec3(0.2126,0.7152,0.0722))*m.a;
        }
        if (maskMode == 3 || maskMode == 4 || maskMode == 6) coverage = 1.0-coverage;
        }
        sampleColor.rgb = sampleColor.rgb * lightColor.rgb + (sampleColor.a - sampleColor.rgb) * darkColor;
        sampleColor *= lightColor.a;
        color = coverage * sampleColor * vec4(tint.rgb * tint.a, tint.a);
        if (encodeOutput && color.a > 0.0) {
          vec3 straight = clamp(color.rgb/color.a,0.0,1.0);
          color.rgb = vec3(gradientEncode(straight.r),gradientEncode(straight.g),gradientEncode(straight.b))*color.a;
        }
      }
      GLSL

    def initialize
      @context = ::GL::Context.current
      @profile = ::GL::Profile.current
      version = @context.string(LibGL::VERSION)
      raise Graphics::Error.new("Renderer requires a current OpenGL context") unless version
      major, minor = parse_version(version)
      if profile.gles?
        raise Graphics::BackendError.new("Renderer requires GLES 3.0 or newer") if major < 3
      else
        raise Graphics::BackendError.new("Renderer requires OpenGL 3.3 or newer") if major < 3 || (major == 3 && minor < 3)
      end
      vertex = ::GL::VertexShader.new(shader_source(VERTEX))
      vertex.compile
      fragment = ::GL::FragmentShader.new(shader_source(FRAGMENT))
      fragment.compile
      @program = ::GL::Program.create([vertex.as(::GL::Shader), fragment.as(::GL::Shader)])
      vertex.delete
      fragment.delete
      @vao = ::GL::VertexArray.new
      @max_anisotropy = detect_anisotropy(major, minor)
      @max_texture_size = @context.integer(LibGL::MAX_TEXTURE_SIZE)
      @max_renderbuffer_size = @context.integer(LibGL::MAX_RENDERBUFFER_SIZE)
      check_error
    end

    # The highest sampler anisotropy this context supports; 1 when neither
    # OpenGL 4.6 nor an anisotropic filtering extension is available.
    # `Sampler3D#anisotropy` and `Sampler#anisotropy` are clamped to it.
    def max_anisotropy : Int32
      @max_anisotropy.to_i
    end

    # GL_TEXTURE_MAX_ANISOTROPY is core in OpenGL 4.6 and otherwise comes
    # from EXT/ARB_texture_filter_anisotropic, under the same enum values.
    private def detect_anisotropy(major : Int32, minor : Int32) : Float32
      supported = !profile.gles? && (major > 4 || (major == 4 && minor >= 6))
      unless supported
        count = @context.integer(LibGL::NUM_EXTENSIONS)
        count.times do |index|
          name = @context.get_stringi(LibGL::EXTENSIONS, index.to_u32)
          next if name.null?
          extension = String.new(name)
          if extension == "GL_EXT_texture_filter_anisotropic" || extension == "GL_ARB_texture_filter_anisotropic"
            supported = true
            break
          end
        end
      end
      return 1_f32 unless supported
      value = 1_f32
      @context.get_floatv(LibGL::MAX_TEXTURE_MAX_ANISOTROPY, pointerof(value))
      check_error
      value < 1_f32 ? 1_f32 : value
    end

    # GL minification filter combining *filter* with *mip* sampling.
    private def min_filter(filter : Graphics::Filter, mip : Graphics::MipFilter) : Int32
      value = case mip
              in .none?    then filter.nearest? ? LibGL::NEAREST : LibGL::LINEAR
              in .nearest? then filter.nearest? ? LibGL::NEAREST_MIPMAP_NEAREST : LibGL::LINEAR_MIPMAP_NEAREST
              in .linear?  then filter.nearest? ? LibGL::NEAREST_MIPMAP_LINEAR : LibGL::LINEAR_MIPMAP_LINEAR
              end
      value.to_i32
    end

    private def anisotropy(requested : Int32) : Float32
      requested.to_f32.clamp(1_f32, @max_anisotropy)
    end

    # Fills levels 1 and below of the texture bound to TEXTURE_2D from
    # level 0. GL filters SRGB8_ALPHA8 levels in linear light.
    private def generate_mipmaps(native : NativeTexture) : Nil
      return if native.levels <= 1
      native.handle.bind(::GL::Texture::Target::Texture2D) do |_, target|
        target.generate_mipmap
        check_error
      end
    end

    private def parse_version(version : String) : Tuple(Int32, Int32)
      version.split.each do |part|
        major, _, rest = part.partition('.')
        if (first = major.to_i?) && (second = rest.to_i?(strict: false))
          return {first, second}
        end
      end
      raise Graphics::BackendError.new("Unrecognized GL version: #{version}")
    end

    def cached_texture_count : Int32
      @textures.size
    end

    def cached_stream_count : Int32
      @floats.size + @indices.size
    end

    # Each render creates a distinct retained GPU output; readback is explicit.
    def render(draws : Enumerable(Graphics::Draw), target : Graphics::RenderTarget) : Graphics::Texture
      check
      render_scope { frame_output(target) { |destination| render_into(draws, target, destination) } }
    end

    private def render_into(draws : Enumerable(Graphics::Draw), target : Graphics::RenderTarget, destination : Graphics::Texture?) : Graphics::Texture
      check
      raise ArgumentError.new("Render target exceeds device texture limit") if target.width > @max_texture_size || target.height > @max_texture_size
      framebuffer = nil.as(::GL::Framebuffer?)
      texture = nil.as(::GL::Texture?)
      begin
        texture = destination ? prepare(destination).handle : ::GL::Texture.new
        unless destination
          if target.format.hdr?
            texture.bind(::GL::Texture::Target::Texture2D) do
              LibGL.tex_image_2d(LibGL::TEXTURE_2D, 0, LibGL::RGBA16F.to_i32, target.width, target.height, 0,
                LibGL::RGBA, LibGL::HALF_FLOAT, Pointer(Void).null)
            end
          else
            texture.rgba8(target.width, target.height)
          end
        end
        framebuffer = ::GL::Framebuffer.new
        framebuffer.attach(texture)
        raise Graphics::BackendError.new("Incomplete graphics framebuffer") if CHECK_ERRORS && !framebuffer.complete?
        paint(draws, target.width, target.height)
        check_error
        return destination if destination
        info = Graphics::ImageInfo.new(target.width, target.height, color_space: Graphics::ColorSpace::Linear,
          alpha_mode: Graphics::AlphaMode::Premultiplied, format: target.format)
        native = track(texture, info, bottom_up: true)

        self.texture(native)
      rescue error
        texture.try(&.delete) unless destination
        raise error
      ensure
        ::GL::FramebufferTarget.new(LibGL::FRAMEBUFFER).unbind
        framebuffer.try(&.delete)
      end
    end

    # Queries cache residency on the device owner without decoding or uploading.
    def prepared?(texture : Graphics::Texture) : Bool
      check
      resource = texture.resource
      if source = resource.source.as?(TextureSource)
        return source.native.device.same?(@device)
      end
      !!@textures[Graphics.cache_key(resource)]?.try(&.source.value.try(&.same?(resource)))
    end

    def prepare(texture : Graphics::Texture) : NativeTexture
      check
      resource = texture.resource
      if source = resource.source.as?(Graphics::NativeTextureSource)
        return prepare_source(source, resource)
      end
      if entry = @textures[Graphics.cache_key(resource)]?
        if entry.source.value.try(&.same?(resource))
          cache_texture(resource)
          return entry.native
        end
        @textures.delete(Graphics.cache_key(resource))
        resource_residency.remove({0_u8, Graphics.cache_key(resource)})
      end
      native = prepare_source(resource.source, resource)
      @textures[Graphics.cache_key(resource)] = TextureEntry.new(resource, native)
      cache_texture(resource)
      native
    end

    def texture(native : NativeTexture) : Graphics::Texture
      check_native(native)
      Graphics::Texture.new(Graphics::TextureResource.new(native.info, TextureSource.new(native)))
    end

    # Allocates a writable RGBA8 texture owned by this renderer. Upload before sampling.
    def dynamic_texture(width : Int32, height : Int32, *, color_space = Graphics::ColorSpace::SRGB,
                        alpha_mode = Graphics::AlphaMode::Straight) : Graphics::Texture
      check
      info = Graphics::ImageInfo.new(width, height, color_space: color_space, alpha_mode: alpha_mode)
      Graphics::Texture.new(Graphics::TextureResource.new(info, DynamicTextureSource.new(allocate_dynamic(info))))
    end

    private def allocate_dynamic(info : Graphics::ImageInfo, levels = 1) : NativeTexture
      raise ArgumentError.new("Image exceeds device texture limit") if info.width > @max_texture_size || info.height > @max_texture_size
      name = ::GL::Texture.new
      begin
        name.rgba8(info.width, info.height, srgb: info.color_space.srgb?)
        check_error
        track(name, info, levels: levels)
      rescue error
        name.delete
        raise error
      end
    end

    private def copy_dynamic(native : NativeTexture) : NativeTexture
      info = native.info
      name = ::GL::Texture.new
      begin
        name.rgba8(info.width, info.height, srgb: info.color_space.srgb?)
        framebuffer = ::GL::Framebuffer.new
        framebuffer.attach(native.handle)
        raise Graphics::BackendError.new("Incomplete texture copy framebuffer") if CHECK_ERRORS && !framebuffer.complete?
        name.bind(::GL::Texture::Target::Texture2D) do |_, target|
          target.copy_tex_sub_image2_d(0, 0, 0, 0, 0, info.width, info.height)
          check_error
        end
        track(name, info)
      rescue error
        name.delete
        raise error
      ensure
        ::GL::FramebufferTarget.new(LibGL::FRAMEBUFFER).unbind
        framebuffer.try(&.delete)
      end
    end

    # Replaces packed RGBA8 pixels in a top-left-origin rectangle without changing the texture.
    # *stride* is the source row pitch in bytes. Padding after the final row is optional.
    def update_texture(texture : Graphics::Texture, pixels : Bytes, *, x : Int32 = 0, y : Int32 = 0,
                       width : Int32 = texture.width, height : Int32 = texture.height, stride : Int32? = nil) : Nil
      native = dynamic_native(texture)
      upload = Graphics::PixelUpload.new(native.info, pixels, x, y, width, height, stride)
      upload_pixels(native, upload, pixels, x, y, width, height)
    end

    private def upload_pixels(native : NativeTexture, upload : Graphics::PixelUpload, pixels : Bytes,
                              x : Int32, y : Int32, width : Int32, height : Int32) : Nil
      pitch = upload.stride
      if pitch % 4 != 0
        pixels = upload.packed
        pitch = upload.row
      end
      native.handle.bind(::GL::Texture::Target::Texture2D) do |_, target|
        @context.pixel_storei(LibGL::UNPACK_ALIGNMENT, 1)
        @context.pixel_storei(LibGL::UNPACK_ROW_LENGTH, pitch // 4)
        begin
          target.tex_sub_image2_d(0, x, y, width, height, LibGL::RGBA, LibGL::UNSIGNED_BYTE, pixels.to_unsafe.as(Void*))
          check_error
        ensure
          @context.pixel_storei(LibGL::UNPACK_ROW_LENGTH, 0)
          ::GL.keep_alive(pixels)
        end
      end
      nil
    end

    # Captures the default framebuffer after presentation and before swapping.
    # *width* and *height* are framebuffer pixels, not logical window units.
    def capture_frame(width : Int32, height : Int32) : Graphics::Image
      check
      info = Graphics::ImageInfo.new(width, height)
      ::GL::FramebufferTarget.new(LibGL::FRAMEBUFFER).unbind
      pixels = @context.read_rgba8(0, 0, width, height)
      check_error
      stride = info.row_stride
      if height > 1
        row_buf = Bytes.new(stride)
        half = height // 2
        half.times do |y|
          top = pixels[y * stride, stride]
          bot = pixels[(height - 1 - y) * stride, stride]
          row_buf.copy_from(top)
          top.copy_from(bot)
          bot.copy_from(row_buf)
        end
      end
      Graphics::Image.new(width, height, pixels)
    end

    def readback(texture : Graphics::Texture) : Graphics::Image
      raise ArgumentError.new("Tone map before RGBA8 readback") unless texture.resource.info.format.rgba8?
      native = prepare(texture)
      info = native.info
      framebuffer = nil.as(::GL::Framebuffer?)
      begin
        framebuffer = ::GL::Framebuffer.new
        framebuffer.attach(native.handle)
        raise Graphics::BackendError.new("Incomplete readback framebuffer") if CHECK_ERRORS && !framebuffer.complete?
        stride = info.width * 4
        pixels = @context.read_rgba8(0, 0, info.width, info.height)
        check_error
        if native.bottom_up? && info.height > 1
          row_buf = Bytes.new(stride)
          half = info.height // 2
          half.times do |y|
            top = pixels[y * stride, stride]
            bot = pixels[(info.height - 1 - y) * stride, stride]
            row_buf.copy_from(top)
            top.copy_from(bot)
            bot.copy_from(row_buf)
          end
        end
        Graphics::Image.new(info.width, info.height, pixels, color_space: info.color_space, alpha_mode: info.alpha_mode)
      ensure
        ::GL::FramebufferTarget.new(LibGL::FRAMEBUFFER).unbind
        framebuffer.try(&.delete)
      end
    end

    # Positions are clip-space after transform. Surface sizing belongs to host.
    def present(texture : Graphics::Texture, width : Int32, height : Int32)
      present([surface_draw(texture)], width, height)
    end

    def present(draws : Enumerable(Graphics::Draw), width : Int32, height : Int32)
      check
      return if width <= 0 || height <= 0
      # Explicit releases wait a whole present, then `glFinish` before deletion.
      release_cycle do
        render_scope do
          ::GL::FramebufferTarget.new(LibGL::FRAMEBUFFER).unbind
          # Enable conversion on sRGB-capable default framebuffers.
          @context.enable(0x8DB9_u32) unless profile.gles? # GL_FRAMEBUFFER_SRGB (missing in old bindings)
          paint(draws, width, height, screen: true)
          check_error
        end
      end
      auto_collect
    end

    # Safe conservative baseline: wait for GPU completion before cache deletion.
    # Call at maintenance points even when the scene isn't repainting.
    def collect
      check
      @context.finish
      flush_deferred_slab_frees
      @textures.reject! do |key, entry|
        dead = entry.source.value.nil?
        if dead
          resource_residency.remove({0_u8, key})
          entry.native.handle.delete
        end
        dead
      end
      @context.collect_garbage
      collect_streams(@floats, 1_u8)
      collect_streams(@indices, 2_u8)
      trim_buffer_slabs(@float_slabs)
      trim_buffer_slabs(@index_slabs)
      trim_resident_storage
    end

    def evict
      check
      @context.finish
      @deferred_slab_frees.clear
      clear_transient_targets
      @frame_targets.try(&.clear)
      @textures.clear
      @context.collect_garbage
      delete_streams(@floats)
      delete_streams(@indices)
      delete_buffer_slabs(@float_slabs)
      delete_buffer_slabs(@index_slabs)
      resource_residency.clear
    end

    private def destroy_transient(texture : Graphics::Texture) : Nil
      @context.finish
      prepare(texture).handle.delete
      nil
    end

    # Reports whether `#close` has run.
    def closed? : Bool
      @closed
    end

    # Releases the renderer's GPU resources on its owner thread. Repeated
    # calls have no effect; later rendering raises `Graphics::ClosedError`.
    def close
      return if @closed
      drop_releases
      evict
      close_3d
      @device.close
      @vao.clear_buffers
      @vao.delete
      @program.delete
      @context.collect_garbage
      @closed = true
    end

    # Native uniform layout: metadata, geometry, two affine rows, sixteen
    # straight colors and packed stop offsets, followed by pattern and effect data.
    private def paint_parameters(material : Graphics::Material) : Array(Float32)
      data = gradient_parameters(material.gradient)
      case effect = material.effect
      when Graphics::ToneMap
        data[116] = 5_f32
        data[117] = effect.exposure
        data[118] = effect.mode.value.to_f32
      when Graphics::Vignette
        data[116] = 11_f32
        data[117] = effect.intensity
        data[118] = effect.smoothness
        data[119] = effect.roundness
        data[120] = effect.color.red
        data[121] = effect.color.green
        data[122] = effect.color.blue
      when Graphics::Antialias
        data[116] = 6_f32
      when Graphics::BlendPass
        raise ArgumentError.new("Blend passes cannot have a coverage mask") if material.mask
        data[116] = 3_f32
        data[117] = effect.mode.value.to_f32
      when Graphics::DisplacementPass
        raise ArgumentError.new("Displacement passes cannot have a coverage mask") if material.mask
        data[116] = 4_f32
        data[117] = effect.red.x
        data[118] = effect.red.y
        data[119] = effect.green.x
        data[120] = effect.green.y
      when Graphics::ColorMatrix
        data[116] = 1_f32
        data[120, 20] = effect.values
      when Graphics::BlurPass
        data[116] = 2_f32
        data[117] = effect.sigma
        data[118] = effect.horizontal? ? 1_f32 : 0_f32
      when Graphics::BloomExtractPass
        data[116] = 7_f32
        data[117] = effect.threshold
        data[118] = effect.knee
      when Graphics::BloomCombinePass
        raise ArgumentError.new("Bloom passes cannot have a coverage mask") if material.mask
        data[116] = 8_f32
        data[117] = effect.intensity
      when Graphics::DepthOfField
        raise ArgumentError.new("Depth-of-field passes cannot have a coverage mask") if material.mask
        data[116] = 9_f32
        data[117] = effect.focus_distance
        data[118] = effect.focus_range
        data[119] = effect.near
        data[120] = effect.far
        data[121] = effect.near_radius
        data[122] = effect.far_radius
        data[123] = effect.orthographic? ? 1_f32 : 0_f32
      when Graphics::ColorLUT
        raise ArgumentError.new("Color LUT passes cannot have a coverage mask") if material.mask
        data[116] = 10_f32
        data[117] = effect.size.to_f32
        data[118] = effect.intensity
        data[119] = effect.srgb_input? ? 1_f32 : 0_f32
      when Nil
      else
        raise ArgumentError.new("Unsupported material effect #{effect.class}")
      end
      if pattern = material.pattern
        region = pattern.region
        t = pattern.transform
        data[96] = pattern.width
        data[97] = pattern.height
        data[98] = pattern.extend_x.value.to_f32
        data[99] = pattern.extend_y.value.to_f32
        data[100] = t.a
        data[101] = t.c
        data[102] = t.e
        data[103] = 0_f32
        data[104] = t.b
        data[105] = t.d
        data[106] = t.f
        data[107] = 0_f32
        data[108] = region.original_width.to_f32
        data[109] = region.original_height.to_f32
        data[110] = region.trim_x.to_f32
        data[111] = region.trim_y.to_f32
        data[112] = region.texture.width.to_f32
        data[113] = region.texture.height.to_f32
        data[114] = 1_f32
        data[115] = pattern.sampler.filter.linear? ? 1_f32 : 0_f32
      end
      data
    end

    # Paint uniforms are uploaded per draw; one scratch array serves every draw.
    @paint_scratch = Array(Float32).new(140, 0_f32)
    @upload_scratch = Bytes.empty

    private def gradient_parameters(gradient : Graphics::Gradient?) : Array(Float32)
      data = @paint_scratch
      data.fill(0_f32)
      return data unless gradient
      stops = gradient.stops
      raise ArgumentError.new("This renderer supports at most 16 gradient stops") if stops.size > 16
      data[1] = gradient.spread.value.to_f32
      data[2] = stops.size.to_f32
      data[3] = gradient.interpolation.value.to_f32
      case gradient
      when Graphics::LinearGradient
        data[0] = 1_f32
        data[4] = gradient.x0
        data[5] = gradient.y0
        data[6] = gradient.x1
        data[7] = gradient.y1
      when Graphics::TwoCircleGradient
        data[0] = 3_f32
        data[4] = gradient.x1
        data[5] = gradient.y1
        data[6] = gradient.radius1
        data[7] = gradient.radius0
      when Graphics::RadialGradient
        data[0] = 2_f32
        data[4] = gradient.x
        data[5] = gradient.y
        data[6] = gradient.radius
        data[7] = 0_f32
      else
        raise ArgumentError.new("Unsupported gradient type")
      end
      t = gradient.transform
      data[8] = t.a
      data[9] = t.c
      data[10] = t.e
      data[11] = 0_f32
      data[12] = t.b
      data[13] = t.d
      data[14] = t.f
      data[15] = 0_f32
      if gradient.is_a?(Graphics::TwoCircleGradient)
        data[11] = gradient.x0
        data[15] = gradient.y0
      end
      stops.each_with_index do |stop, i|
        c = stop.color
        base = 16 + i * 4
        data[base] = c.red
        data[base + 1] = c.green
        data[base + 2] = c.blue
        data[base + 3] = c.alpha
        data[80 + i] = stop.offset
      end
      data
    end

    private def check
      raise Graphics::ClosedError.new("Renderer is closed") if @closed
      raise Graphics::Error.new("Renderer used outside owner thread") unless Thread.current == @owner
      raise Graphics::Error.new("Renderer requires its current context") if @context.string(LibGL::VERSION).nil?
    end

    private def check_error
      return unless CHECK_ERRORS
      error = @context.get_error
      raise Graphics::BackendError.new("OpenGL error 0x#{error.to_s(16)}") unless error == LibGL::NO_ERROR
    end

    private def shader_source(source : String) : String
      if profile.gles?
        source.sub("#version 330 core", "#version 300 es\nprecision highp float;\nprecision highp int;")
      else
        source
      end
    end

    private def uniform(name : String) : Int32
      @uniforms[name] ||= @program.uniform_location(name)
    end

    private def supports_drawing_scissor? : Bool
      true
    end

    private def paint(draws, width, height, screen = false)
      @context.disable(0x8DB9_u32) unless screen || profile.gles?
      @context.viewport(0, 0, width, height)
      @context.disable(LibGL::DEPTH_TEST)
      @context.disable(LibGL::CULL_FACE)
      @context.disable(LibGL::SCISSOR_TEST)
      @context.enable(LibGL::BLEND)
      @context.blend_func_separate(LibGL::ONE, LibGL::ONE_MINUS_SRC_ALPHA, LibGL::ONE, LibGL::ONE_MINUS_SRC_ALPHA)
      @context.clear_color(0_f32, 0_f32, 0_f32, 0_f32)
      @context.clear(LibGL::COLOR_BUFFER_BIT)
      @program.use
      @vao.bind
      @context.active_texture(LibGL::TEXTURE0)
      u_image = uniform("image")
      u_encode = uniform("encodeOutput")
      u_g0 = uniform("g[0]")
      u_vtint = uniform("vertexTint")
      u_has_vtint = uniform("hasVertexTint")
      u_mask_img = uniform("maskImage")
      u_mask_mode = uniform("maskMode")
      u_mask_bot = uniform("maskBottomUp")
      u_mask_pre = uniform("maskPremultiplied")
      u_bot = uniform("bottomUp")
      u_region = uniform("region")
      u_rotated = uniform("rotated")
      u_pre = uniform("premultiplied")
      u_tint = uniform("tint")
      u_transform = uniform("transform")

      @context.uniform1i(u_image, 0)
      # GLES default framebuffers (WebGL's above all) have no
      # GL_FRAMEBUFFER_SRGB, so the screen pass encodes linear color itself.
      @context.uniform1i(u_encode, screen && profile.gles? ? 1 : 0)
      scissor = nil.as(Graphics::DrawingScissor?)
      paint_is_zero = false
      last_blend : Graphics::DirectBlend? = Graphics::DirectBlend::SourceOver
      last_mesh_key : Tuple(UInt64, UInt64, UInt64)? = nil
      last_index_offset = 0
      last_tex_id : UInt64? = nil
      last_tex_sampler : Tuple(UInt64, Graphics::Filter, Graphics::MipFilter, Int32)? = nil
      last_has_vtint : Bool? = nil
      last_mask_active : Bool? = nil
      draws.each do |draw|
        if (clip = draw.drawing_scissor) != scissor
          if clip
            @context.enable(LibGL::SCISSOR_TEST) unless scissor
            @context.scissor(clip.left, height - clip.bottom, clip.right - clip.left, clip.bottom - clip.top)
          else
            @context.disable(LibGL::SCISSOR_TEST)
          end
          scissor = clip
        end
        material = draw.material
        plain_paint = material.gradient.nil? && material.effect.nil? && material.pattern.nil?
        unless plain_paint && paint_is_zero
          parameters = paint_parameters(material)
          @context.uniform4fv(u_g0, parameters.size // 4, parameters.to_unsafe)
          paint_is_zero = plain_paint
        end
        mesh = draw.mesh
        unless draw.blend == last_blend
          source, destination, alpha_destination = case draw.blend
                                                   when .additive?
                                                     {LibGL::ONE, LibGL::ONE, LibGL::ONE}
                                                   when .multiply?
                                                     {LibGL::DST_COLOR, LibGL::ONE_MINUS_SRC_ALPHA, LibGL::ONE_MINUS_SRC_ALPHA}
                                                   when .screen?
                                                     {LibGL::ONE, LibGL::ONE_MINUS_SRC_COLOR, LibGL::ONE_MINUS_SRC_ALPHA}
                                                   else
                                                     {LibGL::ONE, LibGL::ONE_MINUS_SRC_ALPHA, LibGL::ONE_MINUS_SRC_ALPHA}
                                                   end
          @context.blend_func_separate(source, destination, LibGL::ONE, alpha_destination)
          last_blend = draw.blend
        end
        if tint = mesh.vertex_tint
          @context.uniform1i(u_vtint, 2)
          @context.uniform1i(u_has_vtint, 1)
          @context.active_texture(LibGL::TEXTURE0 + 2)
          handle = prepare(tint.texture).handle
          handle.bind(::GL::Texture::Target::Texture2D)
          handle.parameter(LibGL::TEXTURE_MIN_FILTER, LibGL::NEAREST.to_i32)
          @context.active_texture(LibGL::TEXTURE0)
          last_has_vtint = true
        elsif last_has_vtint != false
          @context.uniform1i(u_vtint, 0)
          @context.uniform1i(u_has_vtint, 0)
          last_has_vtint = false
        end

        mesh_key = {Graphics.cache_key(mesh.positions), Graphics.cache_key(mesh.uvs), Graphics.cache_key(mesh.indices)}
        unless mesh_key == last_mesh_key
          bind_attribute(0_u32, mesh.positions)
          bind_attribute(1_u32, mesh.uvs)
          idx_slice = upload(mesh.indices, @indices)
          @vao.index_buffer = idx_slice.buffer
          last_index_offset = idx_slice.offset
          last_mesh_key = mesh_key
        end
        region = material.region
        native = prepare(region.texture)
        image = native.info
        if secondary = material.secondary_texture
          mask_native = prepare(secondary)
          @context.active_texture(LibGL::TEXTURE1)
          mask_native.handle.bind(::GL::Texture::Target::Texture2D)
          mask_native.handle.parameter(LibGL::TEXTURE_MIN_FILTER, LibGL::LINEAR.to_i32)
          mask_native.handle.parameter(LibGL::TEXTURE_MAG_FILTER, LibGL::LINEAR.to_i32)
          @context.uniform1i(u_mask_img, 1)
          @context.uniform1i(u_mask_mode, material.mask.try(&.shader_mode.to_i32) || 0)
          @context.uniform1i(u_mask_bot, mask_native.bottom_up? ? 1 : 0)
          @context.uniform1i(u_mask_pre, mask_native.info.alpha_mode.premultiplied? ? 1 : 0)
          @context.active_texture(LibGL::TEXTURE0)
          last_mask_active = true
        elsif last_mask_active != false
          @context.uniform1i(u_mask_img, 0)
          @context.uniform1i(u_mask_mode, 0)
          last_mask_active = false
        end
        tex_id = Graphics.cache_key(native.handle)
        if tex_id != last_tex_id
          native.handle.bind(::GL::Texture::Target::Texture2D)
          @context.uniform1i(u_bot, native.bottom_up? ? 1 : 0)
          @context.uniform1i(u_pre, image.alpha_mode.premultiplied? ? 1 : 0)
          last_tex_id = tex_id
        end
        sampler = material.sampler
        # Image patterns address texels themselves and keep to level 0.
        mip = native.levels > 1 && !material.pattern ? sampler.mip : Graphics::MipFilter::None
        sampler_key = {tex_id, sampler.filter, mip, sampler.anisotropy}
        if sampler_key != last_tex_sampler
          native.handle.parameter(LibGL::TEXTURE_MIN_FILTER, min_filter(sampler.filter, mip))
          native.handle.parameter(LibGL::TEXTURE_MAG_FILTER, (sampler.filter.nearest? ? LibGL::NEAREST : LibGL::LINEAR).to_i32)
          if @max_anisotropy > 1_f32
            ::GL::Texture::Target::Texture2D.tex_parameterf(LibGL::TEXTURE_MAX_ANISOTROPY, mip.none? ? 1_f32 : anisotropy(sampler.anisotropy))
          end
          native.handle.parameter(LibGL::TEXTURE_WRAP_S, LibGL::CLAMP_TO_EDGE.to_i32)
          native.handle.parameter(LibGL::TEXTURE_WRAP_T, LibGL::CLAMP_TO_EDGE.to_i32)
          last_tex_sampler = sampler_key
        end
        @context.uniform4f(u_region, region.x.to_f32 / image.width, region.y.to_f32 / image.height,
          region.width.to_f32 / image.width, region.height.to_f32 / image.height)
        @context.uniform1i(u_rotated, region.rotated ? 1 : 0)
        tint = material.tint
        @context.uniform4f(u_tint, tint.red, tint.green, tint.blue, tint.alpha)
        matrix = draw.transform
        @context.uniform_matrix4fv(u_transform, 1, 0_u8, matrix.to_unsafe)
        @context.draw_elements(LibGL::TRIANGLES, mesh.index_count, LibGL::UNSIGNED_INT, last_index_offset)
      end
      @context.disable(LibGL::SCISSOR_TEST) if scissor
      @vao.unbind
      ::GL::Program.unuse
    end

    private def bind_attribute(location : UInt32, stream : Graphics::Stream(Float32))
      slice = upload(stream, @floats)
      @vao.attribute_buffer(location, slice.buffer, 2, LibGL::FLOAT, offset: slice.offset)
    end

    # Index streams (UInt32) go to the element-array target: WebGL fixes a
    # buffer's target at its first bind, so indices first uploaded as vertex
    # data could never be bound as indices.
    private def upload(stream : Graphics::Stream(T), cache) : BufferSlice forall T
      target = T == UInt32 ? ::GL::Buffer::Target::ElementArray : ::GL::Buffer::Target::Array
      key = Graphics.cache_key(stream)
      if entry = cache[key]?
        if entry.source.value.try(&.same?(stream))
          cache_stream(stream)
          return entry.handle
        end
        old = entry.handle
        if old.slab
          @deferred_slab_frees << old
        else
          old.buffer.delete
        end
        cache.delete(key)
        forget_stream(stream)
      end
      byte_len = stream.size * sizeof(T)
      {% unless flag?(:wasm32) %}
        if IO::ByteFormat::SystemEndian == IO::ByteFormat::LittleEndian && byte_len > 0 && byte_len <= SLAB_MAX_ALLOC
          slabs = target == ::GL::Buffer::Target::ElementArray ? @index_slabs : @float_slabs
          slab = nil.as(BufferSlab?)
          offset = nil.as(Int32?)
          slabs.each do |candidate|
            if allocated = candidate.alloc(byte_len)
              slab = candidate
              offset = allocated
              break
            end
          end
          unless slab && offset
            cap = (256 * 1024) << {slabs.size, 4}.min
            cap = SLAB_SIZE if cap > SLAB_SIZE || cap < byte_len
            created = BufferSlab.new(target, cap)
            slabs << created
            slab = created
            offset = created.alloc(byte_len).not_nil!
          end
          begin
            slab.buffer.bind(target) do |_, bound|
              ptr = LibGL.map_buffer_range(bound, LibC::SSizeT.new(offset), LibC::SSizeT.new(byte_len),
                LibGL::MAP_WRITE_BIT | LibGL::MAP_UNSYNCHRONIZED_BIT)
              if ptr.null?
                scratch = upload_scratch_slice(byte_len)
                stream.source.open do |io|
                  io.read_fully(scratch)
                  raise IO::Error.new("Excess scalar stream content") unless io.read_byte.nil?
                end
                LibGL.buffer_sub_data(bound, LibC::SSizeT.new(offset), LibC::SSizeT.new(byte_len), scratch.to_unsafe.as(Void*))
                ::GL.keep_alive(scratch)
              else
                begin
                  mapped = Slice.new(ptr.as(UInt8*), byte_len)
                  stream.source.open do |io|
                    io.read_fully(mapped)
                    raise IO::Error.new("Excess scalar stream content") unless io.read_byte.nil?
                  end
                ensure
                  LibGL.unmap_buffer(bound)
                end
              end
            end
            check_error
            slice = BufferSlice.new(slab.buffer, offset, byte_len, slab)
            cache[key] = CacheEntry(Graphics::Stream(T)).new(stream, slice)
            cache_stream(stream)
            return slice
          rescue error
            slab.free(offset, byte_len)
            raise error
          end
        end
      {% end %}
      name = nil.as(::GL::Buffer?)
      begin
        name = ::GL::Buffer.new
        if IO::ByteFormat::SystemEndian == IO::ByteFormat::LittleEndian && byte_len > 0
          scratch = upload_scratch_slice(byte_len)
          stream.source.open do |io|
            io.read_fully(scratch)
            raise IO::Error.new("Excess scalar stream content") unless io.read_byte.nil?
          end
          name.upload_bytes(scratch, target: target)
        else
          data = stream.to_a
          name.upload(data, target: target)
        end
        check_error
        slice = BufferSlice.new(name)
        cache[key] = CacheEntry(Graphics::Stream(T)).new(stream, slice)
        cache_stream(stream)
        slice
      rescue error
        name.try(&.delete)
        raise error
      end
    end

    private def upload_scratch_slice(byte_len : Int32) : Bytes
      if byte_len <= @upload_scratch.size
        @upload_scratch[0, byte_len]
      elsif byte_len <= 4 * 1024 * 1024
        @upload_scratch = Bytes.new(byte_len)
      else
        Bytes.new(byte_len)
      end
    end

    private def flush_deferred_slab_frees : Nil
      return if @deferred_slab_frees.empty?
      @deferred_slab_frees.each(&.release)
      @deferred_slab_frees.clear
    end

    private def trim_buffer_slabs(slabs : Array(BufferSlab)) : Nil
      kept_empty = false
      slabs.reject! do |slab|
        if slab.empty?
          if kept_empty
            slab.delete
            true
          else
            kept_empty = true
            false
          end
        else
          false
        end
      end
    end

    private def delete_buffer_slabs(slabs : Array(BufferSlab)) : Nil
      slabs.each(&.delete)
      slabs.clear
    end

    private def prepare_source(source : Graphics::NativeTextureSource, resource) : NativeTexture
      raise Graphics::IncompatibleDevice.new("No native texture import path for this source")
    end

    # Allocates (once, cached like decoded textures) and refreshes the GPU
    # copy of a `Graphics::StreamingTexture`.
    private def prepare_source(source : Graphics::StreamingSource, resource) : NativeTexture
      key = Graphics.cache_key(resource)
      entry = @textures[key]?
      native = if entry && entry.source.value.try(&.same?(resource))
                 entry.native
               else
                 created = allocate_dynamic(resource.info, resource.mip_levels)
                 @textures[key] = TextureEntry.new(resource, created)
                 created
               end
      cache_texture(resource)
      info = native.info
      revision = native.stream_revision
      native.stream_revision = source.stream.upload_since(revision) do |pixels|
        upload_pixels(native, Graphics::PixelUpload.new(info, pixels, 0, 0, info.width, info.height, nil), pixels, 0, 0, info.width, info.height)
      end
      # Each new revision regenerates the chain from its level 0.
      generate_mipmaps(native) unless native.stream_revision == revision
      native
    end

    private def prepare_source(source : TextureSource, resource) : NativeTexture
      check_native(source.native)
      raise ArgumentError.new("Native texture metadata mismatch") unless source.native.info == resource.info
      source.native
    end

    private def prepare_source(source : Content::Source, resource) : NativeTexture
      decoder = resource.decoder || raise ArgumentError.new("Byte content requires an image decoder")
      image = source.open { |io| decoder.decode(io) }
      info = Graphics::ImageInfo.new(image.width, image.height, image.row_stride, image.color_space, image.alpha_mode)
      raise Content::ChangedSource.new("Decoded image metadata changed") unless info == resource.info
      raise ArgumentError.new("Image exceeds device texture limit") if image.width > @max_texture_size || image.height > @max_texture_size
      name = nil.as(::GL::Texture?)
      begin
        row = image.width * 4
        bytes = image.bytes
        if row != image.row_stride
          packed = Bytes.new(row * image.height)
          image.height.times { |y| packed[y * row, row].copy_from(bytes[y * image.row_stride, row]) }
          bytes = packed
        end
        name = ::GL::Texture.new
        name.rgba8(image.width, image.height, bytes, image.color_space.srgb?)
        check_error
        # Client-memory tex_image_2d consumes the pointer before returning.
        # The descriptor and cache retain neither image nor staging bytes.
        native = track(name, info, levels: resource.mip_levels)
        generate_mipmaps(native)
        native
      rescue error
        name.try(&.delete)
        raise error
      end
    end

    private def check_native(native : NativeTexture)
      check
      unless native.device.same?(@device) && !native.device.closed?
        raise Graphics::IncompatibleDevice.new("Texture belongs to another or closed device")
      end
    end

    private def track(name : ::GL::Texture, info : Graphics::ImageInfo, bottom_up = false, *, levels = 1) : NativeTexture
      native = NativeTexture.new(@device, name, info, bottom_up, levels)
      if levels > 1
        name.bind(::GL::Texture::Target::Texture2D) do |_, target|
          target.tex_parameteri(LibGL::TEXTURE_BASE_LEVEL, 0)
          target.tex_parameteri(LibGL::TEXTURE_MAX_LEVEL, levels - 1)
        end
      end

      native
    end

    private def collect_streams(cache, kind : UInt8)
      cache.reject! do |key, entry|
        dead = entry.source.value.nil?
        resource_residency.remove({kind, key}) if dead
        entry.handle.release if dead
        dead
      end
    end

    private def delete_streams(cache)
      cache.each_value do |entry|
        entry.handle.buffer.delete if entry.handle.slab.nil?
      end
      cache.clear
    end
  end
end
