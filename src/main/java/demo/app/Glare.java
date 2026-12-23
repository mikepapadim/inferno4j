package demo.app;

import uk.ac.manchester.tornado.api.KernelContext;
import uk.ac.manchester.tornado.api.math.TornadoMath;
import uk.ac.manchester.tornado.api.tile.PartitionView;
import uk.ac.manchester.tornado.api.tile.Tile;
import uk.ac.manchester.tornado.api.tile.TileContext;
import uk.ac.manchester.tornado.api.types.arrays.FloatArray;

/**
 * What a bright light does to an eye: a glow over the whole picture. That is a convolution with a picture as large as the screen, so it is done
 * with Fourier transforms, where a convolution is a product. Two complex meshes carry three colours.
 */
final class Glare {

    static final int ROWS = 256;
    static final int COLUMNS = 512;
    static final int SIZE = ROWS * COLUMNS;
    static final int COARSE = 3; // dots of the picture for one of the mesh; the rest of the mesh stays dark, or light would come round the edge
    private static final int LINES = 16; // that a tile holds
    static final int ROW_BLOCKS = ROWS / LINES;
    static final int COLUMN_BLOCKS = COLUMNS / LINES;

    private Glare() {
    }

    /** What the glow of one dot looks like, transformed: three bells of different width. Their transforms are bells as well. */
    static float[] bells() {
        float[][] bells = {{1.3f, 0.45f}, {5, 0.33f}, {20, 0.22f}}; // width in dots of the mesh, and part of the light
        var spectrum = new float[2 * SIZE];
        for (int y = 0; y < ROWS; y++) {
            for (int x = 0; x < COLUMNS; x++) {
                double fx = (double) Math.min(x, COLUMNS - x) / COLUMNS;
                double fy = (double) Math.min(y, ROWS - y) / ROWS;
                double sum = 0;
                for (float[] bell : bells) {
                    sum += bell[1] * Math.exp(-2 * Math.PI * Math.PI * bell[0] * bell[0] * (fx * fx + fy * fy));
                }
                spectrum[2 * (y * COLUMNS + x)] = (float) (sum / SIZE); // the transforms themselves do not divide
            }
        }
        return spectrum;
    }

    /** The bright parts of the picture, made smaller. */
    static void load(KernelContext context, FloatArray hdr, FloatArray redGreen, FloatArray blue, int width, int height) {
        int x = context.globalIdx;
        int y = context.globalIdy;
        float r = 0;
        float g = 0;
        float b = 0;
        if (x < width / COARSE && y < height / COARSE) {
            for (int j = 0; j < COARSE; j++) {
                for (int i = 0; i < COARSE; i++) {
                    int dot = 4 * ((y * COARSE + j) * width + x * COARSE + i);
                    r += TornadoMath.min(hdr.get(dot), 8);
                    g += TornadoMath.min(hdr.get(dot + 1), 8);
                    b += TornadoMath.min(hdr.get(dot + 2), 8);
                }
            }
        }
        int at = 2 * (y * COLUMNS + x);
        float part = 1f / (COARSE * COARSE);
        redGreen.set(at, r * part);
        redGreen.set(at + 1, g * part);
        blue.set(at, b * part);
        blue.set(at + 1, 0);
    }

    // tag::tiles[]
    // CUDA Tile kernels. A block works on 16 rows or columns at once, with NVIDIA's cuFFTDx linked into it.

    static void rowsForward(TileContext tiles, FloatArray mesh, FloatArray spectrum) {
        PartitionView in = tiles.partition(tiles.view(mesh, ROWS, COLUMNS, 2), LINES, COLUMNS, 2);
        PartitionView out = tiles.partition(tiles.view(spectrum, ROWS, COLUMNS, 2), LINES, COLUMNS, 2);
        out.store(tiles.fft().fft(in.load(tiles.bidX(), 0, 0), 1), tiles.bidX(), 0, 0);
    }

    static void columns(TileContext tiles, FloatArray spectrum, FloatArray bells) {
        PartitionView s = tiles.partition(tiles.view(spectrum, ROWS, COLUMNS, 2), ROWS, LINES, 2);
        PartitionView b = tiles.partition(tiles.view(bells, ROWS, COLUMNS, 2), ROWS, LINES, 2);
        Tile light = tiles.fft().fft(s.load(0, tiles.bidX(), 0), 0);
        Tile spread = tiles.fft().complexMul(light, b.load(0, tiles.bidX(), 0));
        s.store(tiles.fft().ifft(spread, 0), 0, tiles.bidX(), 0);
    }

    static void rowsInverse(TileContext tiles, FloatArray spectrum, FloatArray mesh) {
        PartitionView in = tiles.partition(tiles.view(spectrum, ROWS, COLUMNS, 2), LINES, COLUMNS, 2);
        PartitionView out = tiles.partition(tiles.view(mesh, ROWS, COLUMNS, 2), LINES, COLUMNS, 2);
        out.store(tiles.fft().ifft(in.load(tiles.bidX(), 0, 0), 1), tiles.bidX(), 0, 0);
    }
    // end::tiles[]

    // tag::kernels[]
    // The same for any GPU, without a library. A group works on one row or column, in memory that its threads share.

    /** Transforms every row; {@code sign} is -1 for forward and 1 for inverse. */
    static void rows(KernelContext context, FloatArray from, FloatArray to, float sign) {
        int id = context.globalIdx;
        float[] line = context.allocateFloatLocalArray(4 * COLUMNS); // two copies of the row: each pass reads one and writes the other
        int i = context.localIdx;
        int half = COLUMNS / 2;
        int start = 2 * COLUMNS * context.groupIdx;
        if (id < SIZE / 2) {
            line[2 * i] = from.get(start + 2 * i);
            line[2 * i + 1] = from.get(start + 2 * i + 1);
            line[2 * (i + half)] = from.get(start + 2 * (i + half));
            line[2 * (i + half) + 1] = from.get(start + 2 * (i + half) + 1);
        }
        context.localBarrier();
        int at = 0;
        for (int done = 1; done < COLUMNS; done *= 2) {
            pass(line, at, i, done, COLUMNS, sign);
            at = 2 * COLUMNS - at;
            context.localBarrier();
        }
        if (id < SIZE / 2) {
            to.set(start + 2 * i, line[at + 2 * i]);
            to.set(start + 2 * i + 1, line[at + 2 * i + 1]);
            to.set(start + 2 * (i + half), line[at + 2 * (i + half)]);
            to.set(start + 2 * (i + half) + 1, line[at + 2 * (i + half) + 1]);
        }
    }

    /** Transforms every column, multiplies it with the bells, and transforms it back. */
    static void columns(KernelContext context, FloatArray spectrum, FloatArray bells) {
        int id = context.globalIdx;
        float[] line = context.allocateFloatLocalArray(4 * ROWS);
        int i = context.localIdx;
        int half = ROWS / 2;
        int upper = 2 * (i * COLUMNS + context.groupIdx);
        int lower = upper + 2 * half * COLUMNS;
        if (id < SIZE / 2) {
            line[2 * i] = spectrum.get(upper);
            line[2 * i + 1] = spectrum.get(upper + 1);
            line[2 * (i + half)] = spectrum.get(lower);
            line[2 * (i + half) + 1] = spectrum.get(lower + 1);
        }
        context.localBarrier();
        int at = 0;
        for (int done = 1; done < ROWS; done *= 2) {
            pass(line, at, i, done, ROWS, -1);
            at = 2 * ROWS - at;
            context.localBarrier();
        }
        if (id < SIZE / 2) {
            float one = bells.get(upper);
            float other = bells.get(lower);
            line[at + 2 * i] *= one;
            line[at + 2 * i + 1] *= one;
            line[at + 2 * (i + half)] *= other;
            line[at + 2 * (i + half) + 1] *= other;
        }
        context.localBarrier();
        for (int done = 1; done < ROWS; done *= 2) {
            pass(line, at, i, done, ROWS, 1);
            at = 2 * ROWS - at;
            context.localBarrier();
        }
        if (id < SIZE / 2) {
            spectrum.set(upper, line[at + 2 * i]);
            spectrum.set(upper + 1, line[at + 2 * i + 1]);
            spectrum.set(lower, line[at + 2 * (i + half)]);
            spectrum.set(lower + 1, line[at + 2 * (i + half) + 1]);
        }
    }

    /** One thread's part of one pass (Stockham, radix 2): joins transforms of {@code done} dots into transforms of twice as many. */
    private static void pass(float[] line, int at, int i, int done, int length, float sign) {
        int k = i & done - 1;
        float angle = sign * 3.14159265f * k / done;
        float cos = TornadoMath.cos(angle);
        float sin = TornadoMath.sin(angle);
        int a = at + 2 * i;
        int b = a + length;
        float re = line[b] * cos - line[b + 1] * sin;
        float im = line[b] * sin + line[b + 1] * cos;
        int to = 2 * length - at + 2 * (2 * (i - k) + k);
        line[to] = line[a] + re;
        line[to + 1] = line[a + 1] + im;
        line[to + 2 * done] = line[a] - re;
        line[to + 2 * done + 1] = line[a + 1] - im;
    }
    // end::kernels[]

    /** The product between two calls of the cuFFT library, where there is no cuFFTDx. */
    static void multiply(KernelContext context, FloatArray spectrum, FloatArray bells) {
        int i = 2 * context.globalIdx;
        spectrum.set(i, spectrum.get(i) * bells.get(i));
        spectrum.set(i + 1, spectrum.get(i + 1) * bells.get(i));
    }
}
