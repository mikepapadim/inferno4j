package demo.app;

import static java.lang.foreign.ValueLayout.ADDRESS;
import static java.lang.foreign.ValueLayout.JAVA_INT;
import static java.lang.foreign.ValueLayout.JAVA_LONG;

import java.lang.foreign.Arena;
import java.lang.foreign.FunctionDescriptor;
import java.lang.foreign.Linker;
import java.lang.foreign.MemoryLayout;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.SymbolLookup;
import java.lang.invoke.MethodHandle;

/** How busy the GPU is, from NVML, the library behind nvidia-smi. It comes with NVIDIA's driver; Java calls it directly. */
final class Meter {

    /** -1 stands for what this GPU does not tell. {@code busy} is for all programs, {@code game} for this one, both in percent of the time. */
    public record Use(int busy, int game, long usedMegabytes, long megabytes, int watts, int degrees) {
    }

    private static final int NAME = 96; // bytes
    private static final int MEMORY = 40; // bytes
    private static final int SAMPLES = 512;
    private static final int SAMPLE = 32; // bytes: process, (gap), time, then four shares, the first for kernels

    private final MethodHandle utilization;
    private final MethodHandle memory;
    private final MethodHandle power;
    private final MethodHandle temperature;
    private final MethodHandle processes;
    private final MemorySegment device;

    private Meter(SymbolLookup library, String name) throws Throwable {
        utilization = function(library, "nvmlDeviceGetUtilizationRates", ADDRESS, ADDRESS);
        memory = function(library, "nvmlDeviceGetMemoryInfo_v2", ADDRESS, ADDRESS);
        power = function(library, "nvmlDeviceGetPowerUsage", ADDRESS, ADDRESS);
        temperature = function(library, "nvmlDeviceGetTemperature", ADDRESS, JAVA_INT, ADDRESS);
        processes = function(library, "nvmlDeviceGetProcessUtilization", ADDRESS, ADDRESS, ADDRESS, JAVA_LONG);
        var start = function(library, "nvmlInit_v2");
        var count = function(library, "nvmlDeviceGetCount_v2", ADDRESS);
        var handle = function(library, "nvmlDeviceGetHandleByIndex_v2", JAVA_INT, ADDRESS);
        var naming = function(library, "nvmlDeviceGetName", ADDRESS, ADDRESS, JAVA_INT);
        try (var arena = Arena.ofConfined()) {
            var out = arena.allocate(JAVA_LONG);
            if ((int) start.invokeExact() != 0 || (int) count.invokeExact(out) != 0) {
                throw new IllegalStateException("NVML does not start");
            }
            MemorySegment found = null;
            var text = arena.allocate(NAME);
            for (int i = 0, all = out.get(JAVA_INT, 0); i < all; i++) {
                var pointer = arena.allocate(ADDRESS);
                if ((int) handle.invokeExact(i, pointer) == 0) {
                    var one = pointer.get(ADDRESS, 0);
                    boolean same = (int) naming.invokeExact(one, text, NAME) == 0 && text.getString(0).equals(name);
                    if (found == null || same) {
                        found = one;
                    }
                    if (same) {
                        break;
                    }
                }
            }
            if (found == null) {
                throw new IllegalStateException("NVML sees no GPU");
            }
            device = found;
        }
    }

    private static MethodHandle function(SymbolLookup library, String name, MemoryLayout... arguments) {
        return Linker.nativeLinker().downcallHandle(library.find(name).orElseThrow(), FunctionDescriptor.of(JAVA_INT, arguments));
    }

    /** @param name of the GPU that draws; null comes back where there is no NVML, as on a Mac */
    static Meter open(String name) {
        try {
            return new Meter(SymbolLookup.libraryLookup("libnvidia-ml.so.1", Arena.global()), name);
        } catch (Throwable e) { // a missing library, or an old one
            return null;
        }
    }

    synchronized Use read() {
        try (var arena = Arena.ofConfined()) {
            var out = arena.allocate(MEMORY, 8);
            int busy = (int) utilization.invokeExact(device, out) == 0 ? out.get(JAVA_INT, 0) : -1;
            out.set(JAVA_INT, 0, MEMORY | 2 << 24); // the version of the structure
            boolean known = (int) memory.invokeExact(device, out) == 0; // version, total, reserved, free, used
            long all = known ? out.get(JAVA_LONG, 8) >> 20 : -1;
            long used = known ? out.get(JAVA_LONG, 32) >> 20 : -1;
            int watts = (int) power.invokeExact(device, out) == 0 ? Math.round(out.get(JAVA_INT, 0) / 1000f) : -1;
            int degrees = (int) temperature.invokeExact(device, 0, out) == 0 ? out.get(JAVA_INT, 0) : -1;
            return new Use(busy, game(arena), used, all, watts, degrees);
        } catch (Throwable e) {
            throw new IllegalStateException("NVML", e);
        }
    }

    /** The share of this process in the last three seconds; the driver does not have a sample for every one. */
    private int game(Arena arena) throws Throwable {
        var samples = arena.allocate((long) SAMPLES * SAMPLE, 8);
        var count = arena.allocateFrom(JAVA_INT, SAMPLES);
        long since = (System.currentTimeMillis() - 3000) * 1000; // in microseconds
        if ((int) processes.invokeExact(device, samples, count, since) != 0) {
            return -1;
        }
        int sum = 0;
        int mine = 0;
        for (int i = 0; i < count.get(JAVA_INT, 0); i++) {
            long at = (long) i * SAMPLE;
            if (samples.get(JAVA_INT, at) == ProcessHandle.current().pid()) {
                sum += samples.get(JAVA_INT, at + 16);
                mine++;
            }
        }
        return mine == 0 ? -1 : sum / mine;
    }
}
