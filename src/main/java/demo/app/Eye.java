package demo.app;

import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;

import uk.ac.manchester.tornado.api.GridScheduler;
import uk.ac.manchester.tornado.api.KernelContext;
import uk.ac.manchester.tornado.api.TaskGraph;
import uk.ac.manchester.tornado.api.TornadoExecutionPlan;
import uk.ac.manchester.tornado.api.WorkerGrid;
import uk.ac.manchester.tornado.api.WorkerGrid1D;
import uk.ac.manchester.tornado.api.WorkerGrid2D;
import uk.ac.manchester.tornado.api.enums.DataTransferMode;
import uk.ac.manchester.tornado.api.enums.TornadoVMBackendType;
import uk.ac.manchester.tornado.api.exceptions.TornadoExecutionPlanException;
import uk.ac.manchester.tornado.api.runtime.TornadoRuntimeProvider;
import uk.ac.manchester.tornado.api.tile.TileContext;
import uk.ac.manchester.tornado.api.types.arrays.FloatArray;
import uk.ac.manchester.tornado.api.types.arrays.IntArray;
import uk.ac.manchester.tornado.cufft.CuFft;

/** Turns a {@link World} into pictures: one plan for the GPU, from rays to the numbers of the screen. */
final class Eye implements AutoCloseable {

    static final int WIDTH = 960;
    static final int HEIGHT = 544;
    private static final int DOTS = WIDTH * HEIGHT;

    /** How the Fourier transforms of {@link Glare} run. */
    enum Fourier {
        TILES("cuFFTDx in CUDA Tile kernels"), LIBRARY("cuFFT"), KERNELS("Fourier transforms in Java kernels"), NONE("no glare");

        final String label;

        Fourier(String label) {
            this.label = label;
        }
    }

    final Fourier fourier;
    final FloatArray view = new FloatArray(Trace.VIEW);
    final FloatArray lights = new FloatArray(Trace.LIGHT * Trace.LIGHTS);
    final IntArray picture = new IntArray(DOTS);
    private final FloatArray hit = new FloatArray(2 * Trace.HIT * DOTS);
    private final FloatArray fallen = new FloatArray(4 * DOTS);
    private final FloatArray a = new FloatArray(4 * DOTS);
    private final FloatArray redGreen = new FloatArray(2 * Glare.SIZE);
    private final FloatArray blue = new FloatArray(2 * Glare.SIZE);
    private final FloatArray spectrum = new FloatArray(2 * Glare.SIZE);
    private final FloatArray bells = FloatArray.fromArray(Glare.bells());
    private final KernelContext context = new KernelContext();
    private final FloatArray before = new FloatArray(Trace.VIEW);
    private final TornadoExecutionPlan plan;
    /** For the training: the light after each round of smoothing. */
    final FloatArray[] levels = new FloatArray[Develop.LEVELS];
    final FloatArray features = new FloatArray(Develop.FEATURES * DOTS / (Develop.CELL * Develop.CELL));
    private final FloatArray shares = new FloatArray((Develop.LEVELS + 1) * DOTS / 4);
    private final FloatArray light = new FloatArray(4 * DOTS);
    boolean keep; // whether the levels and the light come back from the GPU

    /** Chooses the first driver that has a GPU here. TornadoVM by itself takes the first driver, with or without a GPU. */
    static TornadoVMBackendType backend() {
        var runtime = TornadoRuntimeProvider.getTornadoRuntime();
        for (int i = 0; i < runtime.getNumBackends(); i++) {
            if (runtime.getBackend(i).getNumDevices() > 0) {
                var type = runtime.getBackendType(i);
                if (i > 0) {
                    runtime.setDefaultBackend(i);
                }
                return type;
            }
        }
        throw new IllegalStateException("there is no GPU that TornadoVM can use: it needs an NVIDIA GPU with its driver, or a Mac with Apple silicon");
    }

    /** The best that works on this computer. */
    static Eye open(Scene scene, Game game) {
        var ways = ways();
        for (var way : ways) {
            Eye eye = null;
            try {
                eye = new Eye(scene.world, way);
                scene.show(game, 1, eye, 0, Develop.CLEAN);
                eye.look(null);
                return eye;
            } catch (RuntimeException | Error e) {
                if (eye != null) {
                    eye.close();
                }
                if (way == ways.getLast()) {
                    throw e;
                }
                org.jboss.logging.Logger.getLogger("Demo").warnf("%s does not work here, trying the next: %s", way.label, e);
            }
        }
        throw new IllegalStateException();
    }

    /** What may work on this computer, the best first. */
    static List<Fourier> ways() {
        if (backend() != TornadoVMBackendType.CUDA) {
            return List.of(Fourier.KERNELS, Fourier.NONE);
        }
        return tools() ? List.of(Fourier.TILES, Fourier.LIBRARY, Fourier.KERNELS, Fourier.NONE) : List.of(Fourier.LIBRARY, Fourier.KERNELS, Fourier.NONE);
    }

    /** Tile kernels need nvcc of CUDA 13.5 and MathDx, from scripts/install-mathdx.sh; that of jHive will do. */
    static boolean tools() {
        for (String folder : new String[] {".inferno4j", ".jhive"}) {
            var home = Path.of(System.getProperty("user.home"), folder);
            if (Files.exists(home.resolve("toolkit/bin/nvcc")) && Files.exists(home.resolve("mathdx-tile"))) {
                setIfAbsent("tornado.cuda.nvcc", home.resolve("toolkit/bin/nvcc"));
                setIfAbsent("tornado.cuda.mathdx.home", home.resolve("mathdx-tile"));
                return true;
            }
        }
        return false;
    }

    private static void setIfAbsent(String key, Path value) {
        System.getProperties().putIfAbsent(key, value.toString());
    }

    Eye(World world, Fourier fourier) {
        backend();
        this.fourier = fourier;
        var past = new FloatArray(4 * DOTS);
        var depth = new FloatArray(DOTS);
        view.set(Trace.LENS, 1);
        view.set(Trace.COS, 1);
        before.set(Trace.LENS, 1);
        before.set(Trace.COS, 1);
        for (int i = 0; i < levels.length; i++) {
            levels[i] = new FloatArray(4 * DOTS);
        }
        var l0 = levels[0];
        var l1 = levels[1];
        var l2 = levels[2];
        var l3 = levels[3];
        var l4 = levels[4];
        var grids = new GridScheduler();
        // tag::plan[]
        var rays = new TaskGraph("rays")
                .transferToDevice(DataTransferMode.FIRST_EXECUTION, world.walls, world.texels, hit, fallen, past, depth, l0, l1, l2, l3, l4)
                .transferToDevice(DataTransferMode.EVERY_EXECUTION, world.map, world.sectors, world.things, world.crowd, lights, view, before)
                .task("light", Trace::light, context, world.map, world.walls, world.sectors, world.texels, world.things, world.crowd, lights, view, hit, fallen, WIDTH, HEIGHT)
                .task("steady", Develop::steady, context, view, before, hit, fallen, past, depth, l0, WIDTH, HEIGHT)
                .task("remember", Develop::remember, context, hit, l0, past, depth)
                .task("smooth1", Develop::smooth, context, hit, l0, l1, 1, WIDTH, HEIGHT)
                .task("smooth2", Develop::smooth, context, hit, l1, l2, 2, WIDTH, HEIGHT)
                .task("smooth3", Develop::smooth, context, hit, l2, l3, 4, WIDTH, HEIGHT)
                .task("smooth4", Develop::smooth, context, hit, l3, l4, 8, WIDTH, HEIGHT)
                .task("summary", Develop::summary, context, hit, l0, l1, l2, l3, l4, features, WIDTH, HEIGHT)
                .transferToHost(DataTransferMode.UNDER_DEMAND, features, l0, l1, l2, l3, l4)
                .persistOnDevice(hit, fallen, view, l0, l1, l2, l3, l4);
        // here the network, in jitNN, turns the features into shares
        var mixed = print("mixed").transferToDevice(DataTransferMode.FIRST_EXECUTION, light)
                .transferToDevice(DataTransferMode.EVERY_EXECUTION, shares)
                .task("mix", Develop::mix, context, l0, l1, l2, l3, l4, shares, light, WIDTH, HEIGHT);
        var smoothest = print("smoothest"); // without the network
        // end::plan[]
        for (String task : new String[] {"light", "steady", "smooth1", "smooth2", "smooth3", "smooth4"}) {
            grids.addWorkerGrid("rays." + task, screen());
        }
        grids.addWorkerGrid("mixed.mix", screen());
        grids.addWorkerGrid("rays.summary", new WorkerGrid2D(WIDTH / Develop.CELL, HEIGHT / Develop.CELL));
        grids.addWorkerGrid("rays.remember", new WorkerGrid1D(DOTS));
        finish(mixed, "mixed", light, grids);
        finish(smoothest, "smoothest", l4, grids);
        mixed.transferToHost(DataTransferMode.UNDER_DEMAND, light);
        plan = new TornadoExecutionPlan(rays.snapshot(), mixed.snapshot(), smoothest.snapshot()).withGridScheduler(grids);
    }

    private TaskGraph print(String name) {
        return new TaskGraph(name).consumeFromDevice("rays", hit, fallen, view, levels[0], levels[1], levels[2], levels[3], levels[4])
                .transferToDevice(DataTransferMode.FIRST_EXECUTION, a, redGreen, blue, spectrum, bells);
    }

    /** From light to the picture. */
    private void finish(TaskGraph graph, String name, FloatArray clean, GridScheduler grids) {
        graph.task("colour", Develop::colour, context, view, hit, clean, fallen, a)
                .task("load", Glare::load, context, a, redGreen, blue, WIDTH, HEIGHT);
        grids.addWorkerGrid(name + ".colour", new WorkerGrid1D(DOTS));
        grids.addWorkerGrid(name + ".load", new WorkerGrid2D(Glare.COLUMNS, Glare.ROWS));
        grids.addWorkerGrid(name + ".print", screen());
        int number = 0;
        for (var mesh : new FloatArray[] {redGreen, blue}) {
            number++;
            if (fourier == Fourier.TILES) {
                var tiles = new TileContext();
                graph.task("rowsForward" + number, Glare::rowsForward, tiles, mesh, spectrum)
                        .task("columns" + number, Glare::columns, tiles, spectrum, bells)
                        .task("rowsInverse" + number, Glare::rowsInverse, tiles, spectrum, mesh);
                grids.addWorkerGrid(name + ".rowsForward" + number, blocks(Glare.ROW_BLOCKS));
                grids.addWorkerGrid(name + ".columns" + number, blocks(Glare.COLUMN_BLOCKS));
                grids.addWorkerGrid(name + ".rowsInverse" + number, blocks(Glare.ROW_BLOCKS));
            } else if (fourier == Fourier.LIBRARY) {
                graph.libraryTask("forward" + number, CuFft::cufftForward2dC2C, mesh, spectrum, Glare.ROWS, Glare.COLUMNS)
                        .task("multiply" + number, Glare::multiply, context, spectrum, bells)
                        .libraryTask("inverse" + number, CuFft::cufftInverse2dC2C, spectrum, mesh, Glare.ROWS, Glare.COLUMNS);
                grids.addWorkerGrid(name + ".multiply" + number, new WorkerGrid1D(Glare.SIZE));
            } else if (fourier == Fourier.KERNELS) {
                graph.task("rowsForward" + number, Glare::rows, context, mesh, spectrum, -1f)
                        .task("columns" + number, Glare::columns, context, spectrum, bells)
                        .task("rowsInverse" + number, Glare::rows, context, spectrum, mesh, 1f);
                grids.addWorkerGrid(name + ".rowsForward" + number, lines(Glare.COLUMNS));
                grids.addWorkerGrid(name + ".columns" + number, lines(Glare.ROWS));
                grids.addWorkerGrid(name + ".rowsInverse" + number, lines(Glare.COLUMNS));
            }
        }
        graph.task("print", Develop::print, context, view, a, redGreen, blue, picture, WIDTH, HEIGHT)
                .transferToHost(DataTransferMode.EVERY_EXECUTION, picture);
    }

    private static WorkerGrid screen() {
        var grid = new WorkerGrid2D(WIDTH, HEIGHT);
        grid.setLocalWork(8, 8, 1);
        return grid;
    }

    private static WorkerGrid blocks(int count) {
        var grid = new WorkerGrid1D(count);
        grid.setLocalWork(1, 1, 1);
        return grid;
    }

    /** One group for each row or column of the mesh, and in it one thread for every two dots. */
    static WorkerGrid lines(int length) {
        var grid = new WorkerGrid1D(Glare.SIZE / 2);
        grid.setLocalWork(length / 2, 1, 1);
        return grid;
    }

    /** @param cleaner says how to mix the levels; null for the smoothest everywhere */
    void look(Cleaner cleaner) {
        var seen = plan.withGraph(0).execute();
        if (keep) {
            seen.transferToHost(levels);
        }
        if (keep || cleaner != null) {
            seen.transferToHost(features);
        }
        if (cleaner != null) {
            cleaner.look(features, shares);
        }
        var printed = plan.withGraph(cleaner != null ? 1 : 2).execute();
        if (keep && cleaner != null) {
            printed.transferToHost(light);
        }
        for (int i = 0; i < Trace.VIEW; i++) {
            before.set(i, view.get(i));
        }
    }

    /** For the tests: the light as it was mixed, if it was kept. */
    float[] light() {
        return light.toHeapArray();
    }

    String device() {
        return plan.getDevice(0).getPhysicalDevice().getDeviceName();
    }

    @Override
    public void close() {
        try {
            plan.close();
        } catch (TornadoExecutionPlanException e) {
            throw new IllegalStateException("could not release the GPU", e);
        }
    }
}
