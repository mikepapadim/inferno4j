package demo.app;

import java.io.IOException;
import java.io.UncheckedIOException;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.charset.StandardCharsets;
import java.util.List;
import java.util.function.Function;

import io.quarkus.runtime.Quarkus;
import io.quarkus.runtime.StartupEvent;
import jakarta.enterprise.event.Observes;
import jakarta.inject.Inject;
import jakarta.ws.rs.GET;
import jakarta.ws.rs.NotFoundException;
import jakarta.ws.rs.POST;
import jakarta.ws.rs.Path;
import jakarta.ws.rs.PathParam;
import jakarta.ws.rs.Produces;
import jakarta.ws.rs.core.Response;
import org.eclipse.microprofile.config.inject.ConfigProperty;
import org.jboss.logging.Logger;

/** Facts for the page, for run.sh and for check-demo.sh; and the pictures and sounds that the page needs. */
@Path("/api")
public class ArcadeApi {

    /** {@code gpuMillis} is 0 until the GPU has answered. */
    public record Server(String version, int java, long startMillis, long gpuMillis, boolean aotCache) {
    }

    private static volatile long startMillis;

    @Inject
    Arcade arcade;

    @ConfigProperty(name = "quarkus.http.port")
    int port;

    void started(@Observes StartupEvent event) {
        startMillis = Start.millis();
        Logger.getLogger("Quarkus").infof("Quarkus started in %d ms, open http://localhost:%d", startMillis, port);
    }

    @GET
    @Path("/server")
    public Server server() {
        return new Server(Quarkus.class.getPackage().getImplementationVersion(), Runtime.version().feature(), startMillis, arcade.gpuMillis(), Start.AOT_CACHE);
    }

    @GET
    @Path("/status")
    public Arcade.Status status() {
        return arcade.status();
    }

    private Meter meter;
    private boolean looked;

    /** How busy the GPU is; no content where nothing tells it. */
    @GET
    @Path("/gpu")
    public Meter.Use gpu() {
        var status = arcade.status();
        synchronized (this) {
            if (!looked && status.ready()) {
                meter = Meter.open(status.device());
                looked = true;
            }
        }
        return meter == null ? null : meter.read();
    }

    /** @param skill 0 easy, 1 medium, 2 hard */
    @POST
    @Path("/level/{name}/{skill}")
    public void level(@PathParam("name") String name, @PathParam("skill") int skill) {
        arcade.go(name, skill);
    }

    /** @param look one of those in {@link Develop} */
    @POST
    @Path("/look/{look}")
    public void look(@PathParam("look") int look) {
        arcade.look(look);
    }

    /** Lets the {@link Pilot} play, or takes the controls back. */
    @POST
    @Path("/alone/{on}")
    public void alone(@PathParam("on") boolean on) {
        arcade.alone(on);
    }

    public record Plan(String name, int left, int top, int width, int height, String walls, String steps) {
    }

    /** The plan of each level as SVG paths, to choose one by its looks. */
    @GET
    @Path("/plans")
    public List<Plan> plans() {
        var wad = arcade.wad();
        return wad == null ? List.of() : arcade.status().levels().stream().map(name -> plan(wad, name)).toList();
    }

    private static Plan plan(Wad wad, String name) {
        var points = wad.lump(name, "VERTEXES");
        var lines = wad.lump(name, "LINEDEFS");
        var walls = new StringBuilder();
        var steps = new StringBuilder();
        int left = Integer.MAX_VALUE;
        int top = Integer.MAX_VALUE;
        int right = Integer.MIN_VALUE;
        int bottom = Integer.MIN_VALUE;
        for (int at = 0; at + 14 <= lines.limit(); at += 14) {
            var path = lines.getShort(at + 12) == -1 ? walls : steps;
            for (int end = 0; end < 2; end++) {
                int point = 4 * (lines.getShort(at + 2 * end) & 0xffff);
                int x = points.getShort(point);
                int y = -points.getShort(point + 2);
                left = Math.min(left, x);
                right = Math.max(right, x);
                top = Math.min(top, y);
                bottom = Math.max(bottom, y);
                path.append(end == 0 ? 'M' : 'L').append(x).append(' ').append(y);
            }
        }
        return new Plan(name, left, top, right - left, bottom - top, walls.toString(), steps.toString());
    }

    /** Width, height, left and top as 16 bits each, then red, green, blue and alpha of each dot. */
    @GET
    @Path("/picture/{name}")
    @Produces("application/octet-stream")
    public Response picture(@PathParam("name") String name) {
        return lump(name, "[A-Z0-9]{4,8}", wad -> {
            var picture = wad.patch(name);
            var bytes = ByteBuffer.allocate(8 + 4 * picture.pixels().length).order(ByteOrder.LITTLE_ENDIAN);
            bytes.putShort((short) picture.width()).putShort((short) picture.height()).putShort((short) picture.left()).putShort((short) picture.top());
            for (int dot : picture.pixels()) {
                bytes.putInt(dot & 0xff00ff00 | (dot & 0xff) << 16 | dot >> 16 & 0xff);
            }
            return bytes.array();
        });
    }

    @GET
    @Path("/sound/{name}")
    @Produces("application/octet-stream")
    public Response sound(@PathParam("name") String name) {
        return lump(name, "DS[A-Z0-9]{1,6}", wad -> {
            var lump = wad.lump(name);
            var bytes = new byte[lump.remaining()];
            lump.get(lump.position(), bytes);
            return bytes;
        });
    }

    private Response lump(String name, String allowed, Function<Wad, byte[]> read) {
        var wad = arcade.wad();
        if (wad == null || !name.matches(allowed) || !wad.has(name)) {
            throw new NotFoundException();
        }
        return Response.ok(read.apply(wad)).header("Cache-Control", "max-age=3600").build();
    }

    /** The kernels as they are in the source, for "Show the code". */
    @GET
    @Path("/code")
    public String code() {
        boolean java = arcade.status().glare().equals(Eye.Fourier.KERNELS.label);
        return part("Cleaner", "network") + "\n\n\n// The glow, with " + (java ? Eye.Fourier.KERNELS : Eye.Fourier.TILES).label + "\n\n" + part("Glare", java ? "kernels" : "tiles") + "\n\n\n// How each dot is found again in the frame before\n\n" + part("Develop", "steady") + "\n\n\n// All that runs for one frame\n\n" + part("Eye", "plan");
    }

    private static String part(String file, String tag) {
        try (var in = ArcadeApi.class.getResourceAsStream("/code/" + file + ".java")) {
            String all = new String(in.readAllBytes(), StandardCharsets.UTF_8);
            return all.substring(all.indexOf('\n', all.indexOf("// tag::" + tag)) + 1, all.indexOf("// end::" + tag)).stripTrailing().stripIndent();
        } catch (IOException e) {
            throw new UncheckedIOException(e);
        }
    }
}
