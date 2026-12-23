package demo.app;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.awt.image.BufferedImage;
import java.io.File;
import java.util.List;
import java.util.Random;
import java.util.stream.IntStream;

import javax.imageio.ImageIO;

import org.junit.jupiter.api.Assumptions;
import org.junit.jupiter.api.BeforeAll;
import org.junit.jupiter.api.Test;
import uk.ac.manchester.tornado.api.GridScheduler;
import uk.ac.manchester.tornado.api.KernelContext;
import uk.ac.manchester.tornado.api.TaskGraph;
import uk.ac.manchester.tornado.api.TornadoExecutionPlan;
import uk.ac.manchester.tornado.api.enums.DataTransferMode;
import uk.ac.manchester.tornado.api.types.arrays.FloatArray;

/** The kernels on the GPU. */
class EyeTest {

    private static Wad wad;

    @BeforeAll
    static void read() throws Exception {
        wad = new Wad(Data.freedoom(_ -> { }));
    }

    /** The same fixed scene with one kind of transform. */
    private static int[] draw(Eye.Fourier fourier, int look, int frames, String save) throws Exception {
        var level = new Level(wad, "E1M2");
        var game = new Game(level, 1);
        var scene = new Scene(wad, level, game);
        try (var eye = new Eye(scene.world, fourier)) {
            for (int i = 0; i < frames; i++) {
                scene.show(game, 1, eye, i, look);
                eye.look(null);
            }
            int[] picture = eye.picture.toHeapArray();
            if (save != null) {
                var image = new BufferedImage(Eye.WIDTH, Eye.HEIGHT, BufferedImage.TYPE_INT_BGR);
                image.getRaster().setDataElements(0, 0, Eye.WIDTH, Eye.HEIGHT, picture);
                ImageIO.write(image, "png", new File("target/" + save + ".png"));
            }
            return picture;
        }
    }

    /** The same view, a few frames after everything was forgotten, against one that was watched for long. */
    @Test
    void theNetworkIsAtLeastAsGoodAsTheFilter() throws Exception {
        var level = new Level(wad, "E1M2"); // it has not learned from this one
        var game = new Game(level, 1);
        var scene = new Scene(wad, level, game);
        try (var eye = new Eye(scene.world, Eye.Fourier.NONE)) {
            var cleaner = Cleaner.trained();
            double filter = 0;
            double network = 0;
            int frame = 0;
            for (int turn = 0; turn < 4; turn++) {
                game.player.angle += 1.57f;
                for (int i = 0; i < 400; i++) {
                    scene.show(game, 1, eye, frame++, Develop.CLEAN);
                    eye.view.set(Develop.SUDDEN, i == 0 ? 0 : 400);
                    eye.look(null);
                }
                eye.keep = true;
                eye.look(null);
                eye.keep = false;
                float[] light = eye.levels[0].toHeapArray();
                for (int i = 0; i < 10; i++) {
                    scene.show(game, 1, eye, frame++, Develop.CLEAN);
                    eye.view.set(Develop.SUDDEN, i == 0 ? 0 : 24);
                    eye.keep = i == 9;
                    eye.look(i == 9 ? cleaner : null);
                    eye.keep = false;
                }
                network += wrong(eye.light(), light);
                filter += wrong(eye.levels[4].toHeapArray(), light);
            }
            System.out.printf("wrong by, in 1/255: filter %.2f, network %.2f%n", filter / 4, network / 4);
            assertTrue(network < filter, network + " against " + filter);
        }
    }

    private static double wrong(float[] a, float[] b) {
        double sum = 0;
        for (int i = 0; i < a.length; i++) {
            if (i % 4 != 3) {
                sum += Math.abs(a[i] / (1 + a[i]) - b[i] / (1 + b[i]));
            }
        }
        return 255 * sum / (a.length * 0.75);
    }

    private static double difference(int[] a, int[] b) {
        long sum = 0;
        for (int i = 0; i < a.length; i++) {
            for (int shift = 0; shift < 24; shift += 8) {
                sum += Math.abs((a[i] >> shift & 0xff) - (b[i] >> shift & 0xff));
            }
        }
        return sum / (3.0 * a.length);
    }

    @Test
    void cuFFTDxAndCuFFTGiveTheSamePicture() throws Exception {
        Assumptions.assumeTrue(Eye.tools(), "needs scripts/install-mathdx.sh");
        var tiles = draw(Eye.Fourier.TILES, Develop.CLEAN, 8, "tiles");
        var library = draw(Eye.Fourier.LIBRARY, Develop.CLEAN, 8, null);
        assertTrue(difference(tiles, library) < 0.05, "difference " + difference(tiles, library));
        assertTrue(difference(tiles, draw(Eye.Fourier.NONE, Develop.CLEAN, 8, null)) > 0.2, "there is a glare");
    }

    @Test
    void javaKernelsAndCuFFTGiveTheSamePicture() throws Exception {
        Assumptions.assumeTrue(Eye.ways().contains(Eye.Fourier.LIBRARY), "needs an NVIDIA GPU");
        var kernels = draw(Eye.Fourier.KERNELS, Develop.CLEAN, 8, null);
        var library = draw(Eye.Fourier.LIBRARY, Develop.CLEAN, 8, null);
        assertTrue(difference(kernels, library) < 0.05, "difference " + difference(kernels, library));
    }

    /** The transforms in Java kernels, against the sum that they stand for: every dot spreads its light over the mesh in three bells. */
    @Test
    void javaKernelsSpreadLightLikeTheBells() throws Exception {
        Eye.backend();
        int[][] lamps = {{40, 30, 5}, {300, 100, 2}, {511, 255, 3}, {0, 128, 1}}; // column, row, light; at the edge, light comes round
        var mesh = new FloatArray(2 * Glare.SIZE);
        var spectrum = new FloatArray(2 * Glare.SIZE);
        var bells = FloatArray.fromArray(Glare.bells());
        mesh.init(0);
        for (int[] lamp : lamps) {
            int at = 2 * (lamp[1] * Glare.COLUMNS + lamp[0]);
            mesh.set(at, lamp[2]);
            mesh.set(at + 1, -lamp[2] / 2f);
        }
        var context = new KernelContext();
        var graph = new TaskGraph("glare")
                .transferToDevice(DataTransferMode.EVERY_EXECUTION, mesh, spectrum, bells)
                .task("forward", Glare::rows, context, mesh, spectrum, -1f)
                .task("columns", Glare::columns, context, spectrum, bells)
                .task("inverse", Glare::rows, context, spectrum, mesh, 1f)
                .transferToHost(DataTransferMode.EVERY_EXECUTION, mesh);
        var grids = new GridScheduler();
        grids.addWorkerGrid("glare.forward", Eye.lines(Glare.COLUMNS));
        grids.addWorkerGrid("glare.columns", Eye.lines(Glare.ROWS));
        grids.addWorkerGrid("glare.inverse", Eye.lines(Glare.COLUMNS));
        try (var plan = new TornadoExecutionPlan(graph.snapshot()).withGridScheduler(grids)) {
            plan.execute();
        }
        var spread = spread(Glare.bells());
        for (int y = 0; y < Glare.ROWS; y += 5) {
            for (int x = 0; x < Glare.COLUMNS; x += 3) {
                double light = 0;
                for (int[] lamp : lamps) {
                    light += lamp[2] * spread[(y - lamp[1] & Glare.ROWS - 1) * Glare.COLUMNS + (x - lamp[0] & Glare.COLUMNS - 1)];
                }
                int at = 2 * (y * Glare.COLUMNS + x);
                assertEquals(light, mesh.get(at), 1e-6, x + " " + y);
                assertEquals(-light / 2, mesh.get(at + 1), 1e-6, x + " " + y);
            }
        }
    }

    /** How one dot spreads: the plain sum of the inverse transform, in double precision. The bells are real and even, so cosines are enough. */
    private static double[] spread(float[] bells) {
        var rows = new double[Glare.SIZE];
        var all = new double[Glare.SIZE];
        for (int y = 0; y < Glare.ROWS; y++) {
            for (int x = 0; x < Glare.COLUMNS; x++) {
                for (int k = 0; k < Glare.COLUMNS; k++) {
                    rows[y * Glare.COLUMNS + x] += bells[2 * (y * Glare.COLUMNS + k)] * COSINES[k * x * (512 / Glare.COLUMNS) & 511];
                }
            }
        }
        for (int y = 0; y < Glare.ROWS; y++) {
            for (int k = 0; k < Glare.ROWS; k++) {
                for (int x = 0; x < Glare.COLUMNS; x++) {
                    all[y * Glare.COLUMNS + x] += rows[k * Glare.COLUMNS + x] * COSINES[k * y * (512 / Glare.ROWS) & 511];
                }
            }
        }
        return all;
    }

    private static final double[] COSINES = IntStream.range(0, 512).mapToDouble(i -> Math.cos(2 * Math.PI * i / 512)).toArray();

    @Test
    void cleaningRemovesTheGrain() throws Exception {
        var best = Eye.ways().getFirst();
        var truth = draw(best, Develop.CLEAN, 60, "clean");
        double clean = difference(truth, draw(best, Develop.CLEAN, 6, null));
        double grainy = difference(truth, draw(best, Develop.GRAINY, 6, "grainy"));
        draw(best, Develop.CLASSIC, 2, "classic");
        assertTrue(clean < grainy / 3, clean + " against " + grainy);
    }

    @Test
    void aViewFromOutsideTheLevelDoesNoHarm() throws Exception {
        var level = new Level(wad, "E1M1");
        var game = new Game(level, 1);
        var scene = new Scene(wad, level, game);
        try (var eye = new Eye(scene.world, Eye.Fourier.NONE)) {
            for (float far : new float[] {-1e5f, 1e5f, 0}) {
                scene.show(game, 1, eye, 0, Develop.CLEAN);
                eye.view.set(Trace.X, far);
                eye.view.set(Trace.Y, -far);
                eye.look(null);
            }
            assertEquals(0xff, eye.picture.get(0) >>> 24);
        }
    }

    /** The rays of the GPU kernel, run as plain Java, against the bullets of the game, which are written on their own. */
    @Test
    void raysAndBulletsMeetTheSameWalls() {
        var level = new Level(wad, "E1M1");
        var game = new Game(level, 1);
        var scene = new Scene(wad, level, game);
        var view = new FloatArray(Trace.VIEW);
        view.set(Trace.MAP_LEFT, level.left);
        view.set(Trace.MAP_BOTTOM, level.bottom);
        scene.world.gather(List.of());
        scene.world.moveSectors();
        scene.world.moveWalls(0);
        var world = scene.world;
        var hit = new FloatArray(Trace.HIT);
        var random = new Random(5);
        int walls = 0;
        for (int i = 0; i < 2000; i++) {
            float angle = random.nextFloat() * 6.28f;
            float x = game.player.x;
            float y = game.player.y;
            float z = game.player.z + 41;
            Trace.ray(world.map, world.walls, world.sectors, world.texels, world.things, world.crowd, view, hit, 0, x, y, z, (float) Math.cos(angle), (float) Math.sin(angle), 0, 1e5f);
            float bullet = game.wallAhead(angle, 0);
            if (hit.get(Trace.T) < 3e4f && Math.abs(hit.get(Trace.NZ)) < 0.5f) {
                assertTrue(hit.get(Trace.T) <= bullet + 0.5f, "a grille may stop light, but nothing lets it through: " + hit.get(Trace.T) + " " + bullet);
                walls += Math.abs(hit.get(Trace.T) - bullet) < 0.5f ? 1 : 0;
            }
        }
        assertTrue(walls > 1800, walls + " of 2000");
    }
}
