# Garnet OpenGL

`require "garnet-renderer-gl"` exposes the single `Garnet::OpenGL::Renderer`. It consumes [generic graphics descriptions](../graphics/README.md) without loading ECS, GLFW, STB or GLEW, and performs no require-time graphics initialization.

```crystal
require "garnet-renderer-gl"
require "garnet-platform-glfw"

Garnet::Platform::GLFWHost.open(800, 600, "Game") do |host|
  renderer = Garnet::OpenGL::Renderer.new
  begin
    # Build generic texture/mesh/material draws, then:
    output = renderer.render(draws, Garnet::Graphics::RenderTarget.new(256, 256))
    native = output.to_gpu(renderer)
    renderer.present(screen_draws, *host.framebuffer_size)
    host.swap_buffers
    pixels = renderer.readback(output) # optional; render itself stays on GPU
  ensure
    renderer.close
  end
end
```

The snippet sketches application-owned draw lists; see [the executable example](examples/primitives.cr) for a complete program. Native execution requires a current OpenGL 3.3 core context, kept on the renderer's owner until teardown. The renderer owns GL state while in use. Arbitrarily interleaving native calls is not supported.

## Preparation and ownership

On native builds, texture views of one `Graphics::StorageImage` share
the same GL handle. Check `renderer.features.compute?` before dispatching
a compute pass. WebGL2 cannot import compute images and raises
`Graphics::IncompatibleDevice` when asked to prepare one. Ordinary
textures and streaming uploads work independently of compute support.

`Texture#to_gpu(renderer)` delegates to `Renderer#prepare` and returns a retained `NativeTexture`. A descriptor cache hit does not open/decode content. A miss opens its source, decodes and validates metadata, uploads, closes the reader and releases temporary CPU data. Client-memory OpenGL upload calls consume the passed data before returning; no upload pointer escapes.

`Graphics::StreamingTexture` copies upload only what changed: after `StreamingTexture#update(rect, pixels)` the renderer copies each rectangle published since its last upload with `glTexSubImage2D` and `GL_UNPACK_ROW_LENGTH` (the whole frame when it fell behind or the stream is mipmapped). `spec/streaming_rects_spec.cr` covers padded rows and several rectangles between frames.

The descriptor cache weakly references generic resources and strongly retains native wrappers. Native wrappers do not point back to the descriptor. Native-source textures return their wrapper directly without another cache entry. Cache keys are process-local object identities guarded by weak referent identity checks against reuse, not persisted asset IDs. Scalar stream caches remain independent for positions, UVs and indices.

Small index streams can share a GPU buffer. Uploading another slice clears the current vertex array's element binding, so each mesh change reattaches the buffer and selects its slice offset. Consecutive draws of the same mesh reuse that state. The test in `spec/debug_views_spec.cr` loads two neighboring meshes and checks both initial upload and reuse.

`render` creates a distinct GPU allocation/result version. `renderer.texture(native)` wraps a retained native texture as a generic source; `readback(texture)` explicitly obtains a CPU Image. OpenGL output's vertical orientation is handled during sampling/readback. Same-renderer native sources can be reused; other renderer/device identities fail with `Graphics::IncompatibleDevice` until an import/transfer path is implemented.

`collect` drops expired descriptor associations and drains deletions queued by the GL shard. `evict` drops cached preparations, so reloadable generic descriptors prepare again next time. Retained native wrappers and GPU-output descriptors survive eviction. Both maintenance operations wait for GPU completion before native deletion. Invoke maintenance even for static scenes when resources have been dropped. `present` also sweeps automatically every `auto_collect_interval` (two seconds by default; `nil` disables it), so removing content from a scene is enough to release its GPU copies once the GC has reclaimed the source. Collection timing follows GC; it is not a deterministic VRAM budget guarantee.

`close` waits, releases renderer-owned buffers/program state and invalidates retained outputs; it is idempotent. Native textures are typed `GL::Texture` objects held by their wrappers, with finalization handled by the GL shard. Keep the matching `GL::Context` current and close the renderer before destroying the native context. The GLFW host scopes the dispatcher automatically; other hosts should wrap their current-context lifetime in `GL::Context.open`. No GL calls run directly in finalizers.

Asynchronous fences, cross-device transfers, hard residency budgets and dedicated render-thread orchestration remain future work. Default framebuffer sRGB conversion is enabled where supported; HDR/display color management is not implemented. On Windows, where `opengl32.dll` exports only OpenGL 1.1, `LibGL` dispatches through the `gl` shard's loader; `Platform::GLFWHost` installs GLFW's resolver with `GL.load`, and other hosts must call `GL.load` with their context current before creating the renderer. The Windows CI job runs the desktop specs on Mesa's llvmpipe `opengl32.dll`.

## Scene integration

`require "garnet-scene"` loads backend-neutral ECS components and `Garnet::Scene`. It extracts mixed drawings with accumulated placement, independently sized sprites, mesh/vector primitives, group opacity, masks and viewports. See [scene](../scene/README.md) and [vector](../vector/README.md).

The `garnet-renderer-gl/systems/render` producer renders these descriptions and presents the resulting texture through its GLFW host. The migrated card example supplies a centered view explicitly. No global GLFW initialization or hidden renderer creation occurs on require.

## Compressed and HDR textures

Precomputed textures (KTX2 files from the texture importer, `.hdr`/`.exr`
environment maps; see [graphics](../graphics/README.md#compressed-and-hdr-textures))
upload their stored levels with `glCompressedTexImage2D` (or as `RGBA16F`
half floats). `renderer.supports?(format)` reports what the context samples:
S3TC (`BC1`, `BC3`) with `GL_EXT_texture_compression_s3tc` (plus an sRGB
S3TC extension on GLES/WebGL), RGTC (`BC4`, `BC5`) on desktop GL or with
`GL_EXT_texture_compression_rgtc`, BPTC (`BC7`) on GL 4.2+ or with
`GL_ARB/EXT_texture_compression_bptc`, and ASTC with
`GL_KHR_texture_compression_astc_ldr` (GLES 3.2, WebGL's
`WEBGL_compressed_texture_astc`). Other formats are decoded to RGBA8 on the
CPU before upload, so they draw the same everywhere: macOS's OpenGL 4.1, for
instance, samples BC1-BC5 natively and decodes BC7 and ASTC.
`spec/texture_formats_spec.cr` compares each format's drawn mip levels with
its CPU decoding.

## Mesh vertex streams

3D meshes bind their streams to vertex attributes 0-8: position, UV set 0,
normal, joint indices and weights, colour, then `Mesh3D#extra_uvs` (UV sets
1-3) at 6-8. A stream the mesh lacks leaves its attribute array disabled,
so meshes without extra UV sets cost nothing extra. Materials pick a set per
texture with `Material3D#uv_set` and `MaterialMap3D#uv_set`; see the
[shared contract](../graphics/README.md#depth-tested-scenes).
`spec/uv_sets_spec.cr` renders every set and an occlusion map on set 1.

At the start of each nonempty 3D pass, optional physical maps, the lightmap
and the scene depth input have a complete white texture. This lets an unlit
world-space UI surface draw first on a fresh context. Material maps and
the scene depth copy replace those bindings as needed. Custom shaders
should still check the material flags before using optional maps.

## 3D multisampling

A `Frame3D` whose target has `RenderTarget#msaa` above 1 (see the [shared 3D contract](../graphics/README.md#depth-tested-scenes)) renders into multisampled color and `DEPTH_COMPONENT24` renderbuffers, and a `glBlitFramebuffer` resolves the color into the returned texture. Before SSAO and edge lines, a blit resolves depth into the single-sampled depth texture they read. The scene-depth copy for soft materials resolves the same way. The count is lowered to `GL_MAX_SAMPLES`. With 1 sample, frames keep the single-sampled path, with no renderbuffers or blits. OpenGL ES 3 and WebGL2 support the same renderbuffers and blits.

## Debug views and GPU timings

`Frame3D#debug_view` (see the [shared contract](../graphics/README.md#debug-views-and-gpu-timings)) applies to the main scene pass; shadow, depth and mask passes are unchanged. In any view other than `Lit`, every batch draws with the built-in mesh fragment shader (custom `Material3D#program` fragments are skipped) and the program writes the view's color.

Custom `Vertex3D` shaders and their per-draw parameters run in debug views,
shadow and camera depth, outline masks, normal/roughness and velocity passes.
Camera depth and shadow passes bind the material textures for every custom
vertex draw so heightmap displacement follows the lit silhouette. Meshes
using the built-in vertex stage keep the fast depth path. Motion vectors still
depend on the current and previous clip positions supplied by the shader.

- **Wireframe** sets `glPolygonMode(GL_FRONT_AND_BACK, GL_LINE)` for the pass and restores `GL_FILL` afterwards. OpenGL ES 3 and WebGL2 have no polygon modes, so these builds render the view solid.
- **Overdraw** disables `GL_DEPTH_TEST` and depth writes and blends every batch additively (`ONE`, `ONE`), so pixels shaded more often appear brighter. The pass restores depth testing, the depth mask and the default blend function afterwards.
- **Albedo**, **Normals**, **Depth** and **ShadowCascades** only change the shader's output.

`Renderer#gpu_timings` stays `nil`, so OpenGL reports per-pass GPU timings as unavailable. `GL_TIME_ELAPSED` and timestamp queries are unreliable on macOS's OpenGL driver, and WebGL2 exposes them only behind an optional extension. For GPU pass timings, use the Metal or Vulkan renderer.

## Verification and examples

From the workspace:

```sh
scripts/check-graphics unit
scripts/check-graphics scene
make -C LibSTBImage/src/lib_stb_image/ext
scripts/check-graphics decoder
scripts/check-graphics gpu
scripts/check-graphics build
scripts/check-graphics card
```

Executables are `${TMPDIR:-/tmp}/garnet-graphics-example` and `garnet-card-example`. Set `GARNET_EXAMPLE_FRAMES=120` for an automatically closing run. GPU tests check lazy acquisition/closure, cache reuse, native retention through eviction, incompatible devices, explicit readback, output versions, alpha/color/order and deformation. Scene tests run without creating a window.

## Native API and profiles

The standalone [gl.cr](../gl.cr/README.md) package exports `GL` and `LibGL`. Garnet rendering policy lives here; window/context setup lives in separate hosts. Compile with `-Dgles` for GLES 3 support; desktop requires GL 3.3. `scripts/check-gles` exercises the same generic primitives using the separate EGL pbuffer host. Desktop GLES validation does not establish Android/iOS host support.

Gradient materials use local geometry coordinates and native fragment evaluation on this backend. Linear and centered radial gradients support pad/repeat/reflect spread and up to 16 stops. See the [shared paint contract](../graphics/README.md#gradient-paints) for interpolation and limits.

Image-pattern materials support per-axis repeat/reflect/pad/transparent addressing and local paint transforms. Native shaders honor atlas rotation/trim and filter premultiplied texels without atlas-neighbor bleed. Captured GPU textures are valid pattern sources; see the [image-pattern contract](../graphics/README.md#image-pattern-paints).

The shared composition pipeline also supports two-circle gradients, Gaussian blur, color-matrix effect chains and all sixteen isolated blend modes. See the [graphics effect contract](../graphics/README.md#group-effects-and-blending) for ordering, color space and limits. These are native GPU passes; optional Clipper2 geometry arrives as ordinary meshes.

Use `renderer.dynamic_texture(width, height)` for writable RGBA8 textures,
and `renderer.update_texture(texture, bytes)` to reuse their GPU storage.
Rows are top-down. Supply `x:`, `y:`, `width:`, `height:`, and optional
`stride:` for partial updates. Metal and Vulkan expose the same calls.
Upload the texels before they are sampled.

For a texture or offscreen render, `renderer.readback(texture)` returns
an image. To capture what the OpenGL host is about to display, call
`renderer.capture_frame(*host.framebuffer_size)` after `present` and
before `swap_buffers`. Use `image.bytes` for a top-down copy of the pixels.
