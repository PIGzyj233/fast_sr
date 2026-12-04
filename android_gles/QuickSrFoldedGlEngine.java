package com.fastsr.gles;

import android.annotation.TargetApi;
import android.opengl.GLES20;
import android.opengl.GLES30;
import android.opengl.GLES31;
import android.os.Build;
import android.util.Log;

import java.io.File;
import java.io.FileInputStream;
import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.FloatBuffer;
import java.nio.ShortBuffer;
import java.util.Locale;

/**
 * Standalone zero-copy OpenGL ES 3.1 FP16 Compute Shader inference engine for
 * QuickSRNetFolded15x (720p -> 1080p 1.5x real-time super-resolution).
 *
 * Integration contract (zero third-party dependencies):
 *   1. Pass 1 (caller): blit MediaCodec SurfaceTexture (samplerExternalOES) into a source-resolution GL_TEXTURE_2D.
 *   2. Pass 2 (this class): call ensureLoaded(qsrPath) then render(srcTex2dId, srcW, srcH, targetFboId, vpX, vpY, vpW, vpH).
 *   3. Export .qsr weight packs from deployed checkpoints via `python src/export_gles_weights.py`.
 *
 * Adreno-oriented layout:
 *   - Feature maps: GL_TEXTURE_2D_ARRAY (GL_RGBA16F) with ping-pong A <-> B
 *   - 3x3 conv weights: IEEE-754 FP16 packed in std140 UBOs (< 42 KB/layer) for wave-wide constant broadcast
 *   - 3x3 compute kernel: 4x1 horizontal tiling + row-streaming (zero register spill, 54 texelFetches/pixel)
 */
@TargetApi(Build.VERSION_CODES.LOLLIPOP)
public final class QuickSrFoldedGlEngine {
    private static final String TAG = "QuickSrFoldedGlEngine";
    private static final int MAGIC_QSR1 = 0x31525351; // "QSR1"

    private static final String FULLSCREEN_TRIANGLE_VERT =
            "#version 310 es\n"
            + "out highp vec2 vTexCoord;\n"
            + "void main() {\n"
            + "  highp float x = (gl_VertexID == 1) ? 3.0 : -1.0;\n"
            + "  highp float y = (gl_VertexID == 2) ? 3.0 : -1.0;\n"
            + "  gl_Position = vec4(x, y, 0.0, 1.0);\n"
            + "  vTexCoord = vec2(x, y) * 0.5 + 0.5;\n"
            + "}\n";

    private String loadedModelPath = "";
    private int channels;
    private int c4;
    private int numLayers;

    private int entryWeightTex;
    private int[] bodyWeightUbos;
    private int lastWeightUbo;

    private int entryProgram;
    private int entrySrcSizeLoc = -1;
    private int entryFeatSizeLoc = -1;

    private int conv3x3Program;
    private int conv3x3FeatSizeLoc = -1;

    private int pixelShuffleProgram;
    private int psFeatSizeLoc = -1;

    private int featTexA;
    private int featTexB;
    private int lastTex;
    private int allocatedFeatW;
    private int allocatedFeatH;
    private int allocatedC4;

    private boolean initialized;
    private boolean firstFrameProfiled;

    public boolean isReadyFor(String modelPath) {
        return initialized && modelPath != null && modelPath.equals(loadedModelPath);
    }

    public int getChannels() {
        return channels;
    }

    public int getNumLayers() {
        return numLayers;
    }

    public void ensureLoaded(String modelPath) {
        if (modelPath == null || modelPath.isEmpty()) {
            throw new RuntimeException("QuickSR model path is empty");
        }
        if (initialized && modelPath.equals(loadedModelPath)) {
            return;
        }
        release();
        loadModelWeightsAndShaders(modelPath);
        loadedModelPath = modelPath;
        initialized = true;
        Log.d(TAG, "Loaded QuickSRNetFolded GLES31 UBO-FP16 engine: C=" + channels + ", L=" + numLayers
                + ", path=" + modelPath);
    }

    public void render(int srcTex2dId, int srcW, int srcH, int targetFboId,
                       int vpX, int vpY, int vpW, int vpH) {
        if (!initialized) {
            throw new IllegalStateException("QuickSrFoldedGlEngine not loaded");
        }
        if ((srcW & 1) != 0 || (srcH & 1) != 0 || srcW < 4 || srcH < 4) {
            throw new IllegalArgumentException("Source size must be even >= 4, got " + srcW + "x" + srcH);
        }
        final int featW = srcW >> 1;
        final int featH = srcH >> 1;
        ensureFeatureTextures(featW, featH);

        final boolean profileThisFrame = !firstFrameProfiled;
        firstFrameProfiled = true;
        long t0 = 0L, tEntry = 0L, tBody = 0L, tLast = 0L, tDisp = 0L;
        if (profileThisFrame) {
            GLES20.glFinish();
            t0 = System.nanoTime();
        }

        // 1. Entry Conv (4x4 stride-2 pad-1): srcTex2d -> featTexA
        GLES20.glUseProgram(entryProgram);
        GLES20.glUniform2i(entrySrcSizeLoc, srcW, srcH);
        GLES20.glUniform2i(entryFeatSizeLoc, featW, featH);

        GLES20.glActiveTexture(GLES20.GL_TEXTURE0);
        GLES20.glBindTexture(GLES20.GL_TEXTURE_2D, srcTex2dId);
        GLES20.glActiveTexture(GLES20.GL_TEXTURE1);
        GLES20.glBindTexture(GLES20.GL_TEXTURE_2D, entryWeightTex);
        GLES31.glBindImageTexture(0, featTexA, 0, true, 0, GLES31.GL_WRITE_ONLY, GLES30.GL_RGBA16F);
        GLES31.glDispatchCompute((featW + 7) >> 3, (featH + 7) >> 3, c4);
        GLES31.glMemoryBarrier(GLES31.GL_TEXTURE_FETCH_BARRIER_BIT | GLES31.GL_SHADER_IMAGE_ACCESS_BARRIER_BIT);
        if (profileThisFrame) {
            GLES20.glFinish();
            tEntry = System.nanoTime();
        }

        // 2. Body 3x3 layers (ping-pong featTexA <-> featTexB, 4x1 tiling + FP16 UBO weights)
        final int groupsX = (featW + 31) >> 5;
        final int groupsY = (featH + 7) >> 3;
        GLES20.glUseProgram(conv3x3Program);
        GLES20.glUniform2i(conv3x3FeatSizeLoc, featW, featH);

        int inTex = featTexA;
        int outTex = featTexB;
        for (int i = 0; i < numLayers; i++) {
            GLES20.glActiveTexture(GLES20.GL_TEXTURE0);
            GLES20.glBindTexture(GLES30.GL_TEXTURE_2D_ARRAY, inTex);
            GLES30.glBindBufferBase(GLES30.GL_UNIFORM_BUFFER, 0, bodyWeightUbos[i]);
            GLES31.glBindImageTexture(0, outTex, 0, true, 0, GLES31.GL_WRITE_ONLY, GLES30.GL_RGBA16F);
            GLES31.glDispatchCompute(groupsX, groupsY, c4);
            GLES31.glMemoryBarrier(GLES31.GL_TEXTURE_FETCH_BARRIER_BIT | GLES31.GL_SHADER_IMAGE_ACCESS_BARRIER_BIT);
            int tmp = inTex;
            inTex = outTex;
            outTex = tmp;
        }
        if (profileThisFrame) {
            GLES20.glFinish();
            tBody = System.nanoTime();
        }

        // 3. Last Conv (3x3 C -> 9 subpixel RGB vec4s): inTex -> lastTex
        GLES20.glActiveTexture(GLES20.GL_TEXTURE0);
        GLES20.glBindTexture(GLES30.GL_TEXTURE_2D_ARRAY, inTex);
        GLES30.glBindBufferBase(GLES30.GL_UNIFORM_BUFFER, 0, lastWeightUbo);
        GLES31.glBindImageTexture(0, lastTex, 0, true, 0, GLES31.GL_WRITE_ONLY, GLES30.GL_RGBA16F);
        GLES31.glDispatchCompute(groupsX, groupsY, 9);
        GLES31.glMemoryBarrier(GLES31.GL_TEXTURE_FETCH_BARRIER_BIT);
        GLES31.glBindImageTexture(0, 0, 0, true, 0, GLES31.GL_WRITE_ONLY, GLES30.GL_RGBA16F);
        GLES30.glBindBufferBase(GLES30.GL_UNIFORM_BUFFER, 0, 0);
        if (profileThisFrame) {
            GLES20.glFinish();
            tLast = System.nanoTime();
        }

        // 4. Display pass: PixelShuffle(3) directly into target framebuffer
        GLES20.glBindFramebuffer(GLES20.GL_FRAMEBUFFER, targetFboId);
        GLES20.glUseProgram(pixelShuffleProgram);
        GLES20.glUniform2i(psFeatSizeLoc, featW, featH);
        GLES20.glActiveTexture(GLES20.GL_TEXTURE0);
        GLES20.glBindTexture(GLES30.GL_TEXTURE_2D_ARRAY, lastTex);
        GLES20.glViewport(vpX, vpY, vpW, vpH);
        GLES20.glDrawArrays(GLES20.GL_TRIANGLES, 0, 3);
        if (profileThisFrame) {
            GLES20.glFinish();
            tDisp = System.nanoTime();
            Log.d(TAG, String.format(Locale.US,
                    "FirstFrame profile (%dx%d -> %dx%d): entry=%.2fms, body(%d)=%.2fms, last=%.2fms, disp=%.2fms, total=%.2fms",
                    srcW, srcH, vpW, vpH,
                    (tEntry - t0) / 1e6f, numLayers, (tBody - tEntry) / 1e6f,
                    (tLast - tBody) / 1e6f, (tDisp - tLast) / 1e6f, (tDisp - t0) / 1e6f));
        }

        GLES20.glBindTexture(GLES30.GL_TEXTURE_2D_ARRAY, 0);
        GLES20.glActiveTexture(GLES20.GL_TEXTURE1);
        GLES20.glBindTexture(GLES20.GL_TEXTURE_2D, 0);
        GLES20.glActiveTexture(GLES20.GL_TEXTURE0);
        GLES20.glBindTexture(GLES20.GL_TEXTURE_2D, 0);
    }

    public void release() {
        if (entryProgram != 0) {
            GLES20.glDeleteProgram(entryProgram);
            entryProgram = 0;
        }
        if (conv3x3Program != 0) {
            GLES20.glDeleteProgram(conv3x3Program);
            conv3x3Program = 0;
        }
        if (pixelShuffleProgram != 0) {
            GLES20.glDeleteProgram(pixelShuffleProgram);
            pixelShuffleProgram = 0;
        }
        deleteTex(entryWeightTex);
        entryWeightTex = 0;
        if (bodyWeightUbos != null) {
            for (int buf : bodyWeightUbos) {
                deleteBuf(buf);
            }
            bodyWeightUbos = null;
        }
        deleteBuf(lastWeightUbo);
        lastWeightUbo = 0;
        releaseFeatureTextures();
        loadedModelPath = "";
        channels = 0;
        c4 = 0;
        numLayers = 0;
        initialized = false;
        firstFrameProfiled = false;
    }

    private void loadModelWeightsAndShaders(String modelPath) {
        File file = new File(modelPath);
        if (!file.exists() || !file.isFile()) {
            throw new RuntimeException("QuickSR weight file not found: " + modelPath);
        }
        final int fileLen = (int) file.length();
        if (fileLen < 16) {
            throw new RuntimeException("QuickSR weight file too small: " + fileLen);
        }
        ByteBuffer raw = ByteBuffer.allocateDirect(fileLen).order(ByteOrder.LITTLE_ENDIAN);
        try (FileInputStream fis = new FileInputStream(file)) {
            byte[] chunk = new byte[65536];
            int total = 0;
            while (total < fileLen) {
                int n = fis.read(chunk, 0, Math.min(chunk.length, fileLen - total));
                if (n <= 0) {
                    break;
                }
                raw.put(chunk, 0, n);
                total += n;
            }
            if (total != fileLen) {
                throw new IOException("Short read: " + total + " / " + fileLen);
            }
        } catch (IOException e) {
            throw new RuntimeException("Failed reading QuickSR weights: " + modelPath, e);
        }
        raw.flip();

        int magic = raw.getInt();
        if (magic != MAGIC_QSR1) {
            throw new RuntimeException(String.format(Locale.US, "Invalid QSR magic: 0x%08x", magic));
        }
        int ch = raw.getInt();
        int layers = raw.getInt();
        int flags = raw.getInt();
        if (ch <= 0 || (ch & 3) != 0 || layers <= 0 || flags != 0) {
            throw new RuntimeException("Unsupported QSR header: C=" + ch + ", L=" + layers + ", flags=" + flags);
        }
        this.channels = ch;
        this.c4 = ch >> 2;
        this.numLayers = layers;

        final int entryW = 49;
        final int entryFloats = c4 * entryW * 4;
        final int layerW = c4 * 36 + 1;
        final int bodyFloats = c4 * layerW * 4;
        final int lastFloats = 9 * layerW * 4;
        final int expectedBytes = 16 + (entryFloats + layers * bodyFloats + lastFloats) * 4;
        if (fileLen != expectedBytes) {
            throw new RuntimeException("QSR size mismatch: got " + fileLen + ", expected " + expectedBytes);
        }

        final int maxOutC4 = Math.max(c4, 9);
        final int weightsUvec4PerOc = c4 * 18;
        final int totalWeightUvec4 = maxOutC4 * weightsUvec4PerOc;
        final int totalBiasUvec4 = (maxOutC4 + 1) >> 1;
        final int uboTotalUvec4 = totalWeightUvec4 + totalBiasUvec4;

        FloatBuffer fb = raw.asFloatBuffer();
        GLES20.glPixelStorei(GLES20.GL_UNPACK_ALIGNMENT, 4);

        fb.position(0);
        entryWeightTex = uploadWeightTexture2D(fb, entryW, c4);

        bodyWeightUbos = new int[layers];
        int offset = entryFloats;
        for (int i = 0; i < layers; i++) {
            bodyWeightUbos[i] = uploadLayerWeightUbo(fb, offset, c4, c4, uboTotalUvec4, totalWeightUvec4);
            offset += bodyFloats;
        }
        lastWeightUbo = uploadLayerWeightUbo(fb, offset, 9, c4, uboTotalUvec4, totalWeightUvec4);

        entryProgram = compileComputeProgram(buildEntryComputeShader());
        entrySrcSizeLoc = GLES20.glGetUniformLocation(entryProgram, "uSrcSize");
        entryFeatSizeLoc = GLES20.glGetUniformLocation(entryProgram, "uFeatSize");

        conv3x3Program = compileComputeProgram(buildConv3x3ComputeShader(c4, uboTotalUvec4, totalWeightUvec4));
        conv3x3FeatSizeLoc = GLES20.glGetUniformLocation(conv3x3Program, "uFeatSize");

        pixelShuffleProgram = compileGraphicsProgram(FULLSCREEN_TRIANGLE_VERT, buildPixelShuffleFragmentShader());
        psFeatSizeLoc = GLES20.glGetUniformLocation(pixelShuffleProgram, "uFeatSize");
        checkGlError("QuickSrFoldedGlEngine.loadModelWeightsAndShaders");
    }

    private static int uploadLayerWeightUbo(FloatBuffer fb, int floatOffset, int outC4, int inC4,
                                            int totalUvec4, int biasBaseUvec4) {
        final int rowStride = (inC4 * 36 + 1) * 4;
        final int totalShorts = totalUvec4 * 8;
        ByteBuffer buf = ByteBuffer.allocateDirect(totalShorts * 2).order(ByteOrder.LITTLE_ENDIAN);
        ShortBuffer sb = buf.asShortBuffer();

        for (int oc = 0; oc < outC4; oc++) {
            int srcRowBase = floatOffset + oc * rowStride;
            int dstOcShortBase = oc * (inC4 * 18) * 8;
            int count = inC4 * 36 * 4;
            for (int j = 0; j < count; j++) {
                sb.put(dstOcShortBase + j, floatToHalf(fb.get(srcRowBase + j)));
            }
        }
        final int biasShortBase = biasBaseUvec4 * 8;
        for (int oc = 0; oc < outC4; oc++) {
            int srcBiasBase = floatOffset + oc * rowStride + inC4 * 36 * 4;
            int dst = biasShortBase + oc * 4;
            for (int k = 0; k < 4; k++) {
                sb.put(dst + k, floatToHalf(fb.get(srcBiasBase + k)));
            }
        }

        buf.position(0);
        int[] ids = new int[1];
        GLES20.glGenBuffers(1, ids, 0);
        int ubo = ids[0];
        GLES20.glBindBuffer(GLES30.GL_UNIFORM_BUFFER, ubo);
        GLES20.glBufferData(GLES30.GL_UNIFORM_BUFFER, totalShorts * 2, buf, GLES20.GL_STATIC_DRAW);
        GLES20.glBindBuffer(GLES30.GL_UNIFORM_BUFFER, 0);
        return ubo;
    }

    private static short floatToHalf(float f) {
        int bits = Float.floatToRawIntBits(f);
        int sign = (bits >>> 16) & 0x8000;
        int val = (bits & 0x7fffffff) + 0x1000;
        if (val >= 0x47800000) {
            if ((bits & 0x7fffffff) >= 0x47800000) {
                if (val < 0x7f800000) {
                    return (short) (sign | 0x7c00);
                }
                return (short) (sign | 0x7c00 | ((bits & 0x007fffff) >>> 13));
            }
            return (short) (sign | 0x7bff);
        }
        if (val >= 0x38800000) {
            return (short) (sign | ((val - 0x38000000) >>> 13));
        }
        if (val < 0x33000000) {
            return (short) sign;
        }
        val = (bits & 0x7fffffff) >>> 23;
        return (short) (sign | (((bits & 0x7fffff) | 0x800000) + (0x800000 >>> (val - 102)) >>> (126 - val)));
    }

    private void ensureFeatureTextures(int featW, int featH) {
        if (featTexA != 0 && allocatedFeatW == featW && allocatedFeatH == featH && allocatedC4 == c4) {
            return;
        }
        releaseFeatureTextures();
        featTexA = createStorageTex2DArray(featW, featH, c4);
        featTexB = createStorageTex2DArray(featW, featH, c4);
        lastTex = createStorageTex2DArray(featW, featH, 9);
        allocatedFeatW = featW;
        allocatedFeatH = featH;
        allocatedC4 = c4;
        checkGlError("QuickSrFoldedGlEngine.ensureFeatureTextures");
    }

    private void releaseFeatureTextures() {
        deleteTex(featTexA);
        deleteTex(featTexB);
        deleteTex(lastTex);
        featTexA = 0;
        featTexB = 0;
        lastTex = 0;
        allocatedFeatW = 0;
        allocatedFeatH = 0;
        allocatedC4 = 0;
    }

    private static int uploadWeightTexture2D(FloatBuffer dataSlice, int width, int height) {
        int[] ids = new int[1];
        GLES20.glGenTextures(1, ids, 0);
        int tex = ids[0];
        GLES20.glBindTexture(GLES20.GL_TEXTURE_2D, tex);
        GLES20.glTexParameteri(GLES20.GL_TEXTURE_2D, GLES20.GL_TEXTURE_MIN_FILTER, GLES20.GL_NEAREST);
        GLES20.glTexParameteri(GLES20.GL_TEXTURE_2D, GLES20.GL_TEXTURE_MAG_FILTER, GLES20.GL_NEAREST);
        GLES20.glTexParameteri(GLES20.GL_TEXTURE_2D, GLES20.GL_TEXTURE_WRAP_S, GLES20.GL_CLAMP_TO_EDGE);
        GLES20.glTexParameteri(GLES20.GL_TEXTURE_2D, GLES20.GL_TEXTURE_WRAP_T, GLES20.GL_CLAMP_TO_EDGE);
        GLES20.glTexImage2D(GLES20.GL_TEXTURE_2D, 0, GLES30.GL_RGBA16F,
                width, height, 0, GLES20.GL_RGBA, GLES20.GL_FLOAT, dataSlice);
        GLES20.glBindTexture(GLES20.GL_TEXTURE_2D, 0);
        return tex;
    }

    private static int createStorageTex2DArray(int width, int height, int depth) {
        int[] ids = new int[1];
        GLES20.glGenTextures(1, ids, 0);
        int tex = ids[0];
        GLES20.glBindTexture(GLES30.GL_TEXTURE_2D_ARRAY, tex);
        GLES20.glTexParameteri(GLES30.GL_TEXTURE_2D_ARRAY, GLES20.GL_TEXTURE_MIN_FILTER, GLES20.GL_NEAREST);
        GLES20.glTexParameteri(GLES30.GL_TEXTURE_2D_ARRAY, GLES20.GL_TEXTURE_MAG_FILTER, GLES20.GL_NEAREST);
        GLES20.glTexParameteri(GLES30.GL_TEXTURE_2D_ARRAY, GLES20.GL_TEXTURE_WRAP_S, GLES20.GL_CLAMP_TO_EDGE);
        GLES20.glTexParameteri(GLES30.GL_TEXTURE_2D_ARRAY, GLES20.GL_TEXTURE_WRAP_T, GLES20.GL_CLAMP_TO_EDGE);
        GLES30.glTexStorage3D(GLES30.GL_TEXTURE_2D_ARRAY, 1, GLES30.GL_RGBA16F, width, height, depth);
        GLES20.glBindTexture(GLES30.GL_TEXTURE_2D_ARRAY, 0);
        return tex;
    }

    private static int compileShader(int type, String source) {
        int shader = GLES20.glCreateShader(type);
        if (shader == 0) {
            throw new RuntimeException("glCreateShader failed: " + GLES20.glGetError());
        }
        GLES20.glShaderSource(shader, source);
        GLES20.glCompileShader(shader);
        int[] status = new int[1];
        GLES20.glGetShaderiv(shader, GLES20.GL_COMPILE_STATUS, status, 0);
        if (status[0] != GLES20.GL_TRUE) {
            String log = GLES20.glGetShaderInfoLog(shader);
            GLES20.glDeleteShader(shader);
            throw new RuntimeException("Shader compile error: " + log);
        }
        return shader;
    }

    private static int compileComputeProgram(String source) {
        int shader = compileShader(GLES31.GL_COMPUTE_SHADER, source);
        int program = GLES20.glCreateProgram();
        GLES20.glAttachShader(program, shader);
        GLES20.glLinkProgram(program);
        int[] status = new int[1];
        GLES20.glGetProgramiv(program, GLES20.GL_LINK_STATUS, status, 0);
        GLES20.glDeleteShader(shader);
        if (status[0] != GLES20.GL_TRUE) {
            String log = GLES20.glGetProgramInfoLog(program);
            GLES20.glDeleteProgram(program);
            throw new RuntimeException("Compute program link error: " + log);
        }
        return program;
    }

    private static int compileGraphicsProgram(String vertSrc, String fragSrc) {
        int vs = compileShader(GLES20.GL_VERTEX_SHADER, vertSrc);
        int fs = compileShader(GLES20.GL_FRAGMENT_SHADER, fragSrc);
        int program = GLES20.glCreateProgram();
        GLES20.glAttachShader(program, vs);
        GLES20.glAttachShader(program, fs);
        GLES20.glLinkProgram(program);
        int[] status = new int[1];
        GLES20.glGetProgramiv(program, GLES20.GL_LINK_STATUS, status, 0);
        GLES20.glDeleteShader(vs);
        GLES20.glDeleteShader(fs);
        if (status[0] != GLES20.GL_TRUE) {
            String log = GLES20.glGetProgramInfoLog(program);
            GLES20.glDeleteProgram(program);
            throw new RuntimeException("Graphics program link error: " + log);
        }
        return program;
    }

    private static void checkGlError(String label) {
        int err = GLES20.glGetError();
        if (err != GLES20.GL_NO_ERROR) {
            throw new RuntimeException(label + " GL error: 0x" + Integer.toHexString(err));
        }
    }

    private static void deleteTex(int tex) {
        if (tex != 0) {
            GLES20.glDeleteTextures(1, new int[]{tex}, 0);
        }
    }

    private static void deleteBuf(int buf) {
        if (buf != 0) {
            GLES20.glDeleteBuffers(1, new int[]{buf}, 0);
        }
    }

    private static String buildEntryComputeShader() {
        return "#version 310 es\n"
                + "precision mediump float;\n"
                + "precision mediump int;\n"
                + "layout(local_size_x = 8, local_size_y = 8, local_size_z = 1) in;\n"
                + "layout(binding = 0) uniform mediump sampler2D uSrcTex;\n"
                + "layout(binding = 1) uniform mediump sampler2D uWeightTex;\n"
                + "layout(rgba16f, binding = 0) writeonly uniform mediump image2DArray uOutImg;\n"
                + "uniform highp ivec2 uSrcSize;\n"
                + "uniform highp ivec2 uFeatSize;\n"
                + "void main() {\n"
                + "  highp int ox = int(gl_GlobalInvocationID.x);\n"
                + "  highp int oy = int(gl_GlobalInvocationID.y);\n"
                + "  int oc4 = int(gl_GlobalInvocationID.z);\n"
                + "  if (ox >= uFeatSize.x || oy >= uFeatSize.y) return;\n"
                + "  mediump vec4 acc = texelFetch(uWeightTex, ivec2(48, oc4), 0);\n"
                + "  highp int bx = ox * 2 - 1;\n"
                + "  highp int by = oy * 2 - 1;\n"
                + "  for (int ky = 0; ky < 4; ++ky) {\n"
                + "    highp int iy = by + ky;\n"
                + "    if (iy < 0 || iy >= uSrcSize.y) continue;\n"
                + "    for (int kx = 0; kx < 4; ++kx) {\n"
                + "      highp int ix = bx + kx;\n"
                + "      if (ix < 0 || ix >= uSrcSize.x) continue;\n"
                + "      mediump vec3 rgb = texelFetch(uSrcTex, ivec2(ix, iy), 0).rgb;\n"
                + "      int bu = (ky * 4 + kx) * 3;\n"
                + "      acc += texelFetch(uWeightTex, ivec2(bu + 0, oc4), 0) * rgb.r;\n"
                + "      acc += texelFetch(uWeightTex, ivec2(bu + 1, oc4), 0) * rgb.g;\n"
                + "      acc += texelFetch(uWeightTex, ivec2(bu + 2, oc4), 0) * rgb.b;\n"
                + "    }\n"
                + "  }\n"
                + "  imageStore(uOutImg, ivec3(ox, oy, oc4), clamp(acc, 0.0, 1.0));\n"
                + "}\n";
    }

    private static String buildConv3x3ComputeShader(int inC4, int uboTotalUvec4, int biasBaseUvec4) {
        return String.format(Locale.US,
                "#version 310 es\n"
                + "#define IN_C4 %d\n"
                + "#define OC_STRIDE %d\n"
                + "#define BIAS_BASE %d\n"
                + "precision mediump float;\n"
                + "precision mediump int;\n"
                + "layout(local_size_x = 8, local_size_y = 8, local_size_z = 1) in;\n"
                + "layout(binding = 0) uniform mediump sampler2DArray uInTex;\n"
                + "layout(std140, binding = 0) uniform LayerWeights {\n"
                + "  highp uvec4 uData[%d];\n"
                + "};\n"
                + "layout(rgba16f, binding = 0) writeonly uniform mediump image2DArray uOutImg;\n"
                + "uniform highp ivec2 uFeatSize;\n"
                + "\n"
                + "mediump vec4 fetchIn(highp int x, highp int y, int ic) {\n"
                + "  if (x < 0 || y < 0 || x >= uFeatSize.x || y >= uFeatSize.y) {\n"
                + "    return vec4(0.0);\n"
                + "  }\n"
                + "  return texelFetch(uInTex, ivec3(x, y, ic), 0);\n"
                + "}\n"
                + "\n"
                + "void macTap(int wIdx, mediump vec4 a, mediump vec4 b, mediump vec4 c, mediump vec4 d,\n"
                + "            inout mediump vec4 acc0, inout mediump vec4 acc1,\n"
                + "            inout mediump vec4 acc2, inout mediump vec4 acc3) {\n"
                + "  highp uvec4 u0 = uData[wIdx];\n"
                + "  highp uvec4 u1 = uData[wIdx + 1];\n"
                + "  mediump vec4 w0 = vec4(unpackHalf2x16(u0.x), unpackHalf2x16(u0.y));\n"
                + "  mediump vec4 w1 = vec4(unpackHalf2x16(u0.z), unpackHalf2x16(u0.w));\n"
                + "  mediump vec4 w2 = vec4(unpackHalf2x16(u1.x), unpackHalf2x16(u1.y));\n"
                + "  mediump vec4 w3 = vec4(unpackHalf2x16(u1.z), unpackHalf2x16(u1.w));\n"
                + "  acc0 += w0 * a.x + w1 * a.y + w2 * a.z + w3 * a.w;\n"
                + "  acc1 += w0 * b.x + w1 * b.y + w2 * b.z + w3 * b.w;\n"
                + "  acc2 += w0 * c.x + w1 * c.y + w2 * c.z + w3 * c.w;\n"
                + "  acc3 += w0 * d.x + w1 * d.y + w2 * d.z + w3 * d.w;\n"
                + "}\n"
                + "\n"
                + "void main() {\n"
                + "  highp int ox0 = int(gl_GlobalInvocationID.x) * 4;\n"
                + "  highp int oy = int(gl_GlobalInvocationID.y);\n"
                + "  int oc4 = int(gl_GlobalInvocationID.z);\n"
                + "  if (ox0 >= uFeatSize.x || oy >= uFeatSize.y) return;\n"
                + "  highp uvec4 bu = uData[BIAS_BASE + (oc4 >> 1)];\n"
                + "  highp uvec2 bHalf = ((oc4 & 1) == 0) ? bu.xy : bu.zw;\n"
                + "  mediump vec4 bias = vec4(unpackHalf2x16(bHalf.x), unpackHalf2x16(bHalf.y));\n"
                + "  mediump vec4 acc0 = bias;\n"
                + "  mediump vec4 acc1 = bias;\n"
                + "  mediump vec4 acc2 = bias;\n"
                + "  mediump vec4 acc3 = bias;\n"
                + "  int ocBase = oc4 * OC_STRIDE;\n"
                + "  for (int ic = 0; ic < IN_C4; ++ic) {\n"
                + "    int icBase = ocBase + ic * 18;\n"
                + "    for (int ky = 0; ky < 3; ++ky) {\n"
                + "      highp int iy = oy + ky - 1;\n"
                + "      if (iy < 0 || iy >= uFeatSize.y) continue;\n"
                + "      mediump vec4 p0 = fetchIn(ox0 - 1, iy, ic);\n"
                + "      mediump vec4 p1 = fetchIn(ox0,     iy, ic);\n"
                + "      mediump vec4 p2 = fetchIn(ox0 + 1, iy, ic);\n"
                + "      mediump vec4 p3 = fetchIn(ox0 + 2, iy, ic);\n"
                + "      mediump vec4 p4 = fetchIn(ox0 + 3, iy, ic);\n"
                + "      mediump vec4 p5 = fetchIn(ox0 + 4, iy, ic);\n"
                + "      int rowW = icBase + ky * 6;\n"
                + "      macTap(rowW,     p0, p1, p2, p3, acc0, acc1, acc2, acc3);\n"
                + "      macTap(rowW + 2, p1, p2, p3, p4, acc0, acc1, acc2, acc3);\n"
                + "      macTap(rowW + 4, p2, p3, p4, p5, acc0, acc1, acc2, acc3);\n"
                + "    }\n"
                + "  }\n"
                + "  imageStore(uOutImg, ivec3(ox0, oy, oc4), clamp(acc0, 0.0, 1.0));\n"
                + "  if (ox0 + 1 < uFeatSize.x) imageStore(uOutImg, ivec3(ox0 + 1, oy, oc4), clamp(acc1, 0.0, 1.0));\n"
                + "  if (ox0 + 2 < uFeatSize.x) imageStore(uOutImg, ivec3(ox0 + 2, oy, oc4), clamp(acc2, 0.0, 1.0));\n"
                + "  if (ox0 + 3 < uFeatSize.x) imageStore(uOutImg, ivec3(ox0 + 3, oy, oc4), clamp(acc3, 0.0, 1.0));\n"
                + "}\n",
                inC4, inC4 * 18, biasBaseUvec4, uboTotalUvec4);
    }

    private static String buildPixelShuffleFragmentShader() {
        return "#version 310 es\n"
                + "precision mediump float;\n"
                + "precision mediump int;\n"
                + "in highp vec2 vTexCoord;\n"
                + "layout(binding = 0) uniform mediump sampler2DArray uLastTex;\n"
                + "uniform highp ivec2 uFeatSize;\n"
                + "layout(location = 0) out mediump vec4 outColor;\n"
                + "void main() {\n"
                + "  highp ivec2 hrSize = uFeatSize * 3;\n"
                + "  highp ivec2 hrIdx = clamp(ivec2(floor(vTexCoord * vec2(hrSize))), ivec2(0), hrSize - ivec2(1));\n"
                + "  highp ivec2 lrIdx = hrIdx / 3;\n"
                + "  ivec2 sub = ivec2(hrIdx - lrIdx * 3);\n"
                + "  int slice = sub.y * 3 + sub.x;\n"
                + "  outColor = vec4(texelFetch(uLastTex, ivec3(lrIdx, slice), 0).rgb, 1.0);\n"
                + "}\n";
    }
}
