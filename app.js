(function () {
  "use strict";

  var CANVAS_W = 1200;
  var CANVAS_H = 675;

  // --- Glyph character sets ---
  const SANSKRIT_CHARS = "अआइईउऊऋॠऌएऐओऔ";

  // --- DOM refs ---
  const canvas = document.getElementById("canvas");
  const canvasWrap = document.getElementById("canvasWrap");
  const placeholder = document.getElementById("placeholder");
  const uploadInput = document.getElementById("imageUpload");
  const fileNameEl = document.getElementById("fileName");
  const exposureSlider = document.getElementById("exposure");
  const contrastSlider = document.getElementById("contrast");
  const ditherScaleSlider = document.getElementById("ditherScale");
  const exposureValueEl = document.getElementById("exposureValue");
  const contrastValueEl = document.getElementById("contrastValue");
  const ditherScaleValueEl = document.getElementById("ditherScaleValue");
  const exportBtn = document.getElementById("exportBtn");

  // --- WebGL setup ---
  const gl = canvas.getContext("webgl", {
    preserveDrawingBuffer: true,
    premultipliedAlpha: false,
    alpha: false,
  });

  if (!gl) {
    alert("WebGL not supported in this browser.");
    return;
  }

  gl.getExtension("OES_texture_float");
  gl.getExtension("OES_texture_float_linear");

  // --- State ---
  let imageTexture = null;
  let imageLoaded = false;
  let needsRender = false;
  let originalImage = null;  // store original Image for re-processing on ratio change

  // Adjustable params
  let params = {
    exposure1: 23,
    contrast1: 64,
    ditherScale: 27,
  };

  // ============================================================
  //  SHADER SOURCES
  // ============================================================

  const VERT_SRC = `
    attribute vec2 a_pos;
    varying vec2 v_uv;
    void main() {
      v_uv = a_pos * 0.5 + 0.5;
      gl_Position = vec4(a_pos, 0.0, 1.0);
    }
  `;

  // --- Image adjustment shader ---
  const IMAGE_FRAG = `
    precision mediump float;
    varying vec2 v_uv;
    uniform sampler2D u_image;
    uniform float u_exposure;
    uniform float u_saturation;
    uniform float u_contrast;
    uniform float u_opacity;

    void main() {
      vec4 color = texture2D(u_image, v_uv);

      // Exposure
      float expMul = 1.0 + u_exposure / 100.0;
      color.rgb *= expMul;

      // Saturation
      float satFactor = u_saturation / 100.0;
      float lum = dot(color.rgb, vec3(0.2126, 0.7152, 0.0722));
      color.rgb = mix(vec3(lum), color.rgb, satFactor);

      // Contrast: pivot around 0.5
      float contFactor = u_contrast / 100.0;
      color.rgb = (color.rgb - 0.5) * contFactor + 0.5;

      color.rgb = clamp(color.rgb, 0.0, 1.0);

      float alpha = u_opacity / 100.0;
      color.a = alpha;

      gl_FragColor = color;
    }
  `;

  // --- Vertical scanline dither shader ---
  // Creates vertical strips with high contrast — bright strips vs dark gaps
  const VDITHER_FRAG = `
    precision mediump float;
    varying vec2 v_uv;
    uniform sampler2D u_image;
    uniform float u_cellSize;    // width of each scanline cell in pixels
    uniform float u_canvasW;
    uniform float u_canvasH;
    uniform float u_gamma;       // brightness curve (0-100)
    uniform float u_phase;       // horizontal offset (0-100)

    void main() {
      vec2 pixelPos = v_uv * vec2(u_canvasW, u_canvasH);

      // Apply phase offset
      float phaseOffset = u_phase / 100.0 * u_cellSize;
      float shiftedX = mod(pixelPos.x + phaseOffset, u_canvasW);

      // Which cell column are we in?
      float cellX = floor(shiftedX / u_cellSize);

      // Cell center UV for sampling image brightness
      vec2 cellCenterUV = vec2(
        (cellX + 0.5) * u_cellSize / u_canvasW,
        v_uv.y
      );
      cellCenterUV.x = clamp(cellCenterUV.x, 0.0, 1.0);

      // Sample image at cell center (quantized horizontally = pixelation)
      vec4 imgColor = texture2D(u_image, cellCenterUV);
      float brightness = dot(imgColor.rgb, vec3(0.2126, 0.7152, 0.0722));

      // Apply gamma curve
      float gammaPow = 0.2 + (u_gamma / 100.0) * 2.8;
      brightness = pow(clamp(brightness, 0.0, 1.0), gammaPow);

      // Position within cell (0 to 1)
      float inCell = mod(shiftedX, u_cellSize) / u_cellSize;

      // Distance from center of the strip
      float distFromCenter = abs(inCell - 0.5);

      // FIXED width bar — same size for all brightness levels
      float barHalf = 0.32;

      // Softer edges — blends the bar into the gap smoothly
      float bar = 1.0 - smoothstep(barHalf - 0.12, barHalf + 0.12, distFromCenter);

      // Bar color: image color, slightly boosted
      vec3 barColor = imgColor.rgb;
      barColor = (barColor - 0.5) * 1.3 + 0.5;
      barColor = clamp(barColor, 0.0, 1.0);

      // Gap color: derived from image too, just darkened
      // This way gaps respond to exposure/contrast changes
      vec3 gapColor = imgColor.rgb * 0.35;

      vec3 finalColor = mix(gapColor, barColor, bar);

      gl_FragColor = vec4(finalColor, 1.0);
    }
  `;

  // --- Glyph dither shader (for Sanskrit characters) ---
  const GLYPH_FRAG = `
    precision mediump float;
    varying vec2 v_uv;
    uniform sampler2D u_image;
    uniform sampler2D u_atlas;
    uniform float u_numGlyphs;
    uniform float u_cellSize;
    uniform float u_canvasW;
    uniform float u_canvasH;
    uniform float u_gamma;
    uniform float u_phase;
    uniform float u_mix;
    uniform float u_atlasW;
    uniform float u_atlasH;
    uniform int u_colorMode;    // 0 = Texture, 1 = Sprite
    uniform int u_background;   // 1 = on

    void main() {
      vec2 pixelPos = v_uv * vec2(u_canvasW, u_canvasH);

      // Apply phase offset
      float phaseOffset = u_phase / 100.0;
      vec2 shiftedPos = pixelPos;
      shiftedPos.x = mod(pixelPos.x + phaseOffset * u_canvasW, u_canvasW);
      shiftedPos.y = mod(pixelPos.y + phaseOffset * u_canvasH, u_canvasH);

      // Which cell are we in?
      float cellX = floor(shiftedPos.x / u_cellSize);
      float cellY = floor(shiftedPos.y / u_cellSize);

      // Cell center UV
      vec2 cellCenterUV = vec2(
        (cellX + 0.5) * u_cellSize / u_canvasW,
        (cellY + 0.5) * u_cellSize / u_canvasH
      );
      cellCenterUV = clamp(cellCenterUV, 0.0, 1.0);

      // Sample image at cell center
      vec4 imgColor = texture2D(u_image, cellCenterUV);
      float rawBrightness = dot(imgColor.rgb, vec3(0.2126, 0.7152, 0.0722));

      // Gamma curve for glyph selection
      float gammaPow = 0.2 + (u_gamma / 100.0) * 2.8;
      float brightness = pow(clamp(rawBrightness, 0.0, 1.0), gammaPow);

      // Random glyph per cell — hash based on cell position
      float hash = fract(sin(cellX * 127.1 + cellY * 311.7) * 43758.5453);
      float glyphIdx = floor(hash * u_numGlyphs);
      glyphIdx = clamp(glyphIdx, 0.0, u_numGlyphs - 1.0);

      // Position within cell (0-1)
      vec2 inCell = vec2(
        mod(shiftedPos.x, u_cellSize) / u_cellSize,
        mod(shiftedPos.y, u_cellSize) / u_cellSize
      );

      // Map to atlas UV
      float glyphW = u_atlasH;
      float atlasU = (glyphIdx * glyphW + inCell.x * glyphW) / u_atlasW;
      float atlasV = inCell.y;

      vec4 glyphSample = texture2D(u_atlas, vec2(atlasU, atlasV));
      float glyphAlpha = glyphSample.a;

      // Color from image at this pixel
      vec3 imgPixel = texture2D(u_image, v_uv).rgb;

      // Only show in dark areas — use raw brightness (before gamma)
      // Characters visible where image is dark, fade out in bright areas
      float darkMask = 1.0 - smoothstep(0.2, 0.45, rawBrightness);

      float mixF = u_mix / 100.0;
      float finalAlpha = glyphAlpha * mixF * darkMask;

      // Slightly brightened so they just barely peek through
      gl_FragColor = vec4(imgPixel * 1.3, finalAlpha);
    }
  `;

  // --- Copy shader ---
  const COPY_FRAG = `
    precision mediump float;
    varying vec2 v_uv;
    uniform sampler2D u_tex;
    void main() {
      gl_FragColor = texture2D(u_tex, v_uv);
    }
  `;

  // --- Screen blend shader ---
  const SCREEN_FRAG = `
    precision mediump float;
    varying vec2 v_uv;
    uniform sampler2D u_base;
    uniform sampler2D u_layer;
    void main() {
      vec4 base = texture2D(u_base, v_uv);
      vec4 layer = texture2D(u_layer, v_uv);
      float a = layer.a;
      vec3 screened = 1.0 - (1.0 - base.rgb) * (1.0 - layer.rgb);
      gl_FragColor = vec4(mix(base.rgb, screened, a), 1.0);
    }
  `;

  // ============================================================
  //  SHADER COMPILATION
  // ============================================================

  function compileShader(type, src) {
    const s = gl.createShader(type);
    gl.shaderSource(s, src);
    gl.compileShader(s);
    if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) {
      console.error("Shader compile error:", gl.getShaderInfoLog(s));
      gl.deleteShader(s);
      return null;
    }
    return s;
  }

  function createProgram(vSrc, fSrc) {
    const vs = compileShader(gl.VERTEX_SHADER, vSrc);
    const fs = compileShader(gl.FRAGMENT_SHADER, fSrc);
    if (!vs || !fs) {
      console.error("Shader compilation failed");
      return null;
    }
    const p = gl.createProgram();
    gl.attachShader(p, vs);
    gl.attachShader(p, fs);
    gl.linkProgram(p);
    if (!gl.getProgramParameter(p, gl.LINK_STATUS)) {
      console.error("Program link error:", gl.getProgramInfoLog(p));
      return null;
    }
    return p;
  }

  // --- Programs ---
  const imageProg = createProgram(VERT_SRC, IMAGE_FRAG);
  const vditherProg = createProgram(VERT_SRC, VDITHER_FRAG);
  const glyphProg = createProgram(VERT_SRC, GLYPH_FRAG);
  const copyProg = createProgram(VERT_SRC, COPY_FRAG);
  const screenProg = createProgram(VERT_SRC, SCREEN_FRAG);

  // --- Uniform locations ---
  function getUniforms(prog, names) {
    const u = {};
    if (!prog) return u;
    names.forEach((n) => (u[n] = gl.getUniformLocation(prog, n)));
    return u;
  }

  const imageUni = getUniforms(imageProg, [
    "u_image", "u_exposure", "u_saturation", "u_contrast", "u_opacity",
  ]);
  const vditherUni = getUniforms(vditherProg, [
    "u_image", "u_cellSize", "u_canvasW", "u_canvasH", "u_gamma", "u_phase",
  ]);
  const glyphUni = getUniforms(glyphProg, [
    "u_image", "u_atlas", "u_numGlyphs", "u_cellSize",
    "u_canvasW", "u_canvasH", "u_gamma", "u_phase", "u_mix",
    "u_atlasW", "u_atlasH", "u_colorMode", "u_background",
  ]);
  const copyUni = getUniforms(copyProg, ["u_tex"]);
  const screenUni = getUniforms(screenProg, ["u_base", "u_layer"]);

  // --- Quad buffer ---
  const quadBuf = gl.createBuffer();
  gl.bindBuffer(gl.ARRAY_BUFFER, quadBuf);
  gl.bufferData(
    gl.ARRAY_BUFFER,
    new Float32Array([-1, -1, 1, -1, -1, 1, 1, 1]),
    gl.STATIC_DRAW
  );

  function bindQuad(prog) {
    const loc = gl.getAttribLocation(prog, "a_pos");
    gl.bindBuffer(gl.ARRAY_BUFFER, quadBuf);
    gl.enableVertexAttribArray(loc);
    gl.vertexAttribPointer(loc, 2, gl.FLOAT, false, 0, 0);
  }

  function drawQuad() {
    gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
  }

  // ============================================================
  //  TEXTURE HELPERS
  // ============================================================

  function createTexFromCanvas(c) {
    const tex = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, tex);
    gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, true);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, c);
    gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, false);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
    return tex;
  }

  function createEmptyTex(w, h) {
    const tex = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, tex);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, w, h, 0, gl.RGBA, gl.UNSIGNED_BYTE, null);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
    return tex;
  }

  function createFBO(w, h) {
    const tex = createEmptyTex(w, h);
    const fb = gl.createFramebuffer();
    gl.bindFramebuffer(gl.FRAMEBUFFER, fb);
    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, tex, 0);
    return { fb, tex };
  }

  // ============================================================
  //  GLYPH ATLAS (Sanskrit only now)
  // ============================================================

  function buildGlyphAtlas(chars, fontSize) {
    const cellSize = fontSize + 4;
    const atlasW = cellSize * chars.length;
    const atlasH = cellSize;

    const c = document.createElement("canvas");
    c.width = atlasW;
    c.height = atlasH;
    const ctx = c.getContext("2d");

    ctx.fillStyle = "#000";
    ctx.fillRect(0, 0, atlasW, atlasH);
    ctx.fillStyle = "#fff";
    ctx.font = `${fontSize}px monospace`;
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";

    for (let i = 0; i < chars.length; i++) {
      ctx.fillText(chars[i], i * cellSize + cellSize / 2, cellSize / 2);
    }

    // Convert luminance to alpha
    const imgData = ctx.getImageData(0, 0, atlasW, atlasH);
    const d = imgData.data;
    for (let i = 0; i < d.length; i += 4) {
      const lum = d[i];
      d[i] = 255;
      d[i + 1] = 255;
      d[i + 2] = 255;
      d[i + 3] = lum;
    }
    ctx.putImageData(imgData, 0, 0);

    const tex = createTexFromCanvas(c);
    return { tex, atlasW, atlasH, cellSize, numGlyphs: chars.length };
  }

  const sanskritAtlas = buildGlyphAtlas([...SANSKRIT_CHARS], 28);

  // ============================================================
  //  FRAMEBUFFERS
  // ============================================================
  var fboA = createFBO(CANVAS_W, CANVAS_H);
  var fboB = createFBO(CANVAS_W, CANVAS_H);
  var fboC = createFBO(CANVAS_W, CANVAS_H);

  function recreateFBOs() {
    // Delete old
    gl.deleteTexture(fboA.tex); gl.deleteFramebuffer(fboA.fb);
    gl.deleteTexture(fboB.tex); gl.deleteFramebuffer(fboB.fb);
    gl.deleteTexture(fboC.tex); gl.deleteFramebuffer(fboC.fb);
    // Create new at current size
    fboA = createFBO(CANVAS_W, CANVAS_H);
    fboB = createFBO(CANVAS_W, CANVAS_H);
    fboC = createFBO(CANVAS_W, CANVAS_H);
  }

  // ============================================================
  //  RENDER HELPERS
  // ============================================================

  function renderToFBO(fbo) {
    if (fbo) {
      gl.bindFramebuffer(gl.FRAMEBUFFER, fbo.fb);
    } else {
      gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    }
    gl.viewport(0, 0, CANVAS_W, CANVAS_H);
  }

  function renderImageLayer(srcTex, exposure, saturation, contrast, opacity, targetFBO) {
    renderToFBO(targetFBO);
    gl.useProgram(imageProg);
    bindQuad(imageProg);

    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, srcTex);
    gl.uniform1i(imageUni.u_image, 0);
    gl.uniform1f(imageUni.u_exposure, exposure);
    gl.uniform1f(imageUni.u_saturation, saturation);
    gl.uniform1f(imageUni.u_contrast, contrast);
    gl.uniform1f(imageUni.u_opacity, opacity);

    gl.disable(gl.BLEND);
    drawQuad();
  }

  function renderVerticalDither(srcTex, scale, gamma, phase, targetFBO) {
    renderToFBO(targetFBO);
    gl.useProgram(vditherProg);
    bindQuad(vditherProg);

    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, srcTex);
    gl.uniform1i(vditherUni.u_image, 0);

    // Scale 0-100 maps to cell width: 2px (scale 0) to 16px (scale 100)
    // Higher scale = thicker lines = more pixelated
    var cellPx = 2.0 + (scale / 100.0) * 14.0;
    gl.uniform1f(vditherUni.u_cellSize, cellPx);
    gl.uniform1f(vditherUni.u_canvasW, CANVAS_W);
    gl.uniform1f(vditherUni.u_canvasH, CANVAS_H);
    gl.uniform1f(vditherUni.u_gamma, gamma);
    gl.uniform1f(vditherUni.u_phase, phase);

    gl.disable(gl.BLEND);
    drawQuad();
  }

  function renderGlyphLayer(srcTex, atlas, opts, targetFBO) {
    renderToFBO(targetFBO);
    gl.useProgram(glyphProg);
    bindQuad(glyphProg);

    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, srcTex);
    gl.uniform1i(glyphUni.u_image, 0);

    gl.activeTexture(gl.TEXTURE1);
    gl.bindTexture(gl.TEXTURE_2D, atlas.tex);
    gl.uniform1i(glyphUni.u_atlas, 1);

    gl.uniform1f(glyphUni.u_numGlyphs, atlas.numGlyphs);
    var cellPx = 4 + (opts.scale / 100) * 56;
    gl.uniform1f(glyphUni.u_cellSize, cellPx);
    gl.uniform1f(glyphUni.u_canvasW, CANVAS_W);
    gl.uniform1f(glyphUni.u_canvasH, CANVAS_H);
    gl.uniform1f(glyphUni.u_gamma, opts.gamma);
    gl.uniform1f(glyphUni.u_phase, opts.phase);
    gl.uniform1f(glyphUni.u_mix, opts.mix !== undefined ? opts.mix : 100);
    gl.uniform1f(glyphUni.u_atlasW, atlas.atlasW);
    gl.uniform1f(glyphUni.u_atlasH, atlas.atlasH);
    gl.uniform1i(glyphUni.u_colorMode, opts.colorMode);
    gl.uniform1i(glyphUni.u_background, opts.background ? 1 : 0);

    gl.disable(gl.BLEND);
    drawQuad();
  }

  function blitCopy(srcTex, targetFBO) {
    renderToFBO(targetFBO);
    gl.useProgram(copyProg);
    bindQuad(copyProg);
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, srcTex);
    gl.uniform1i(copyUni.u_tex, 0);
    gl.disable(gl.BLEND);
    drawQuad();
  }

  function compositeNormal(baseTex, layerTex, targetFBO) {
    renderToFBO(targetFBO);
    gl.disable(gl.BLEND);

    gl.useProgram(copyProg);
    bindQuad(copyProg);
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, baseTex);
    gl.uniform1i(copyUni.u_tex, 0);
    drawQuad();

    gl.enable(gl.BLEND);
    gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
    gl.bindTexture(gl.TEXTURE_2D, layerTex);
    drawQuad();
    gl.disable(gl.BLEND);
  }

  function compositeAdd(baseTex, layerTex, targetFBO) {
    renderToFBO(targetFBO);
    gl.disable(gl.BLEND);

    gl.useProgram(copyProg);
    bindQuad(copyProg);
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, baseTex);
    gl.uniform1i(copyUni.u_tex, 0);
    drawQuad();

    gl.enable(gl.BLEND);
    gl.blendFunc(gl.SRC_ALPHA, gl.ONE);
    gl.bindTexture(gl.TEXTURE_2D, layerTex);
    drawQuad();
    gl.disable(gl.BLEND);
  }

  function compositeScreen(baseTex, layerTex, targetFBO) {
    renderToFBO(targetFBO);
    gl.useProgram(screenProg);
    bindQuad(screenProg);
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, baseTex);
    gl.uniform1i(screenUni.u_base, 0);
    gl.activeTexture(gl.TEXTURE1);
    gl.bindTexture(gl.TEXTURE_2D, layerTex);
    gl.uniform1i(screenUni.u_layer, 1);
    gl.disable(gl.BLEND);
    drawQuad();
  }

  // ============================================================
  //  MAIN RENDER
  // ============================================================

  function render() {
    if (!imageLoaded) return;

    try {
      // LAYER 1: Dark grey background (not pure black — gives the grey tone)
      renderToFBO(fboA);
      gl.clearColor(0.333, 0.333, 0.333, 1.0);
      gl.clear(gl.COLOR_BUFFER_BIT);

      // LAYER 2: Image 1 (bottom) — adjusted, normal blend
      renderImageLayer(
        imageTexture,
        params.exposure1,  // exposure (adjustable)
        0,                 // saturation
        params.contrast1,  // contrast (adjustable)
        68,                // opacity
        fboB
      );
      compositeNormal(fboA.tex, fboB.tex, fboC);
      // fboC = grey bg + image1

      // LAYER 3: Vertical scanline dither
      // Dither is fully opaque (bar colors + dark gaps baked in)
      renderVerticalDither(fboB.tex, params.ditherScale, 34, 44, fboA);
      // fboA = dithered result, copy to fboB for next steps
      blitCopy(fboA.tex, fboB);

      // LAYER 4: Image 2 (same image, high contrast, additive blend)
      renderImageLayer(
        imageTexture,
        16,    // exposure
        0,     // saturation
        200,   // contrast (max)
        25,    // opacity
        fboA
      );
      compositeAdd(fboB.tex, fboA.tex, fboC);
      // fboC = layers 1-4

      // LAYER 5: Sanskrit glyph dither — subtle light overlay on top
      renderImageLayer(
        imageTexture,
        params.exposure1,
        0,
        params.contrast1,
        100,
        fboA
      );
      renderGlyphLayer(fboA.tex, sanskritAtlas, {
        scale: 40,
        gamma: 66,
        phase: 100,
        mix: 55,           // more visible in dark spots
        colorMode: 1,      // Sprite (image colored)
        background: false,  // transparent bg
      }, fboB);
      // Screen blend: light characters visible in dark/shadow areas only
      compositeScreen(fboC.tex, fboB.tex, fboA);

      // Final: blit to screen
      blitCopy(fboA.tex, null);
    } catch (err) {
      console.error("Render error:", err);
    }
  }

  // ============================================================
  //  IMAGE LOADING
  // ============================================================

  function processImage(img) {
    var tempCanvas = document.createElement("canvas");
    tempCanvas.width = CANVAS_W;
    tempCanvas.height = CANVAS_H;
    var ctx = tempCanvas.getContext("2d");

    // Cover mode: scale to fill, center crop
    var imgRatio = img.width / img.height;
    var canvasRatio = CANVAS_W / CANVAS_H;
    var sw, sh, sx, sy;
    if (imgRatio > canvasRatio) {
      sh = img.height;
      sw = img.height * canvasRatio;
      sx = (img.width - sw) / 2;
      sy = 0;
    } else {
      sw = img.width;
      sh = img.width / canvasRatio;
      sx = 0;
      sy = (img.height - sh) / 2;
    }

    ctx.drawImage(img, sx, sy, sw, sh, 0, 0, CANVAS_W, CANVAS_H);

    if (imageTexture) gl.deleteTexture(imageTexture);
    imageTexture = createTexFromCanvas(tempCanvas);
    imageLoaded = true;

    canvasWrap.classList.add("visible");
    placeholder.classList.add("hidden");
    exportBtn.disabled = false;

    fitCanvasWrap();
    requestRender();
  }

  function loadImage(file) {
    var reader = new FileReader();
    reader.onload = function (e) {
      var img = new Image();
      img.onload = function () {
        originalImage = img;
        processImage(img);
      };
      img.src = e.target.result;
    };
    reader.readAsDataURL(file);
  }

  // ============================================================
  //  RENDER LOOP
  // ============================================================

  function requestRender() {
    if (!needsRender) {
      needsRender = true;
      requestAnimationFrame(function () {
        needsRender = false;
        render();
      });
    }
  }

  // ============================================================
  //  ZOOM
  // ============================================================

  function fitCanvasWrap() {
    var main = document.getElementById("main");
    var availW = main.clientWidth - 40;
    var availH = main.clientHeight - 40;
    var ratio = CANVAS_W / CANVAS_H;

    var w, h;
    if (availW / availH > ratio) {
      // Height constrained
      h = availH;
      w = h * ratio;
    } else {
      // Width constrained
      w = availW;
      h = w / ratio;
    }

    canvasWrap.style.width = w + "px";
    canvasWrap.style.height = h + "px";
  }

  var zoomLevel = 100;
  var zoomLevelEl = document.getElementById("zoomLevel");
  var ZOOM_STEP = 10;
  var ZOOM_MIN = 30;
  var ZOOM_MAX = 200;

  function applyZoom() {
    canvasWrap.style.transform = "scale(" + (zoomLevel / 100) + ")";
    canvasWrap.style.transformOrigin = "center center";
    zoomLevelEl.textContent = zoomLevel + "%";
  }

  function zoomIn() {
    zoomLevel = Math.min(ZOOM_MAX, zoomLevel + ZOOM_STEP);
    applyZoom();
  }

  function zoomOut() {
    zoomLevel = Math.min(ZOOM_MAX, Math.max(ZOOM_MIN, zoomLevel - ZOOM_STEP));
    applyZoom();
  }

  document.getElementById("zoomIn").addEventListener("click", zoomIn);
  document.getElementById("zoomOut").addEventListener("click", zoomOut);

  // Keyboard shortcuts: + and - keys
  document.addEventListener("keydown", function (e) {
    // Ignore if typing in an input
    if (e.target.tagName === "INPUT" || e.target.tagName === "TEXTAREA") return;
    if (e.key === "=" || e.key === "+") { zoomIn(); e.preventDefault(); }
    if (e.key === "-" || e.key === "_") { zoomOut(); e.preventDefault(); }
  });

  // ============================================================
  //  EVENT HANDLERS
  // ============================================================

  document.getElementById("uploadLabel").addEventListener("click", function (e) {
    if (e.target !== uploadInput) {
      e.preventDefault();
      uploadInput.click();
    }
  });

  uploadInput.addEventListener("change", function (e) {
    var file = e.target.files[0];
    if (!file) return;
    fileNameEl.textContent = file.name;
    loadImage(file);
  });

  function wireSlider(slider, valueEl, paramKey) {
    slider.addEventListener("input", function () {
      var v = parseInt(slider.value, 10);
      valueEl.textContent = v;
      params[paramKey] = v;
      requestRender();
    });
  }

  wireSlider(exposureSlider, exposureValueEl, "exposure1");
  wireSlider(contrastSlider, contrastValueEl, "contrast1");
  wireSlider(ditherScaleSlider, ditherScaleValueEl, "ditherScale");

  // --- Aspect ratio buttons ---
  document.getElementById("ratioButtons").addEventListener("click", function (e) {
    var btn = e.target.closest(".ratio-btn");
    if (!btn) return;

    // Update active state
    document.querySelectorAll(".ratio-btn").forEach(function (b) { b.classList.remove("active"); });
    btn.classList.add("active");

    // Resize canvas
    var newW = parseInt(btn.dataset.w, 10);
    var newH = parseInt(btn.dataset.h, 10);
    CANVAS_W = newW;
    CANVAS_H = newH;
    canvas.width = newW;
    canvas.height = newH;

    // Fit canvas to new aspect ratio
    fitCanvasWrap();

    // Recreate FBOs at new size
    recreateFBOs();

    // Re-process image if one is loaded
    if (originalImage) {
      processImage(originalImage);
    }
  });

  exportBtn.addEventListener("click", function () {
    if (!imageLoaded) return;
    render();
    canvas.toBlob(function (blob) {
      var url = URL.createObjectURL(blob);
      var a = document.createElement("a");
      a.href = url;
      a.download = "bluethroat-export.png";
      a.click();
      setTimeout(function () { URL.revokeObjectURL(url); }, 1000);
    }, "image/png");
  });
})();
