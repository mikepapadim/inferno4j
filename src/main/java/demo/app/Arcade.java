package demo.app;

import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import java.util.Optional;
import java.util.concurrent.CopyOnWriteArrayList;

import ai.beestream.jitnn.Backend;
import ai.beestream.jitnn.JitnnRuntime;
import io.quarkus.runtime.ShutdownEvent;
import io.quarkus.runtime.StartupEvent;
import jakarta.enterprise.context.ApplicationScoped;
import jakarta.enterprise.event.Observes;
import org.eclipse.microprofile.config.inject.ConfigProperty;
import org.jboss.logging.Logger;
import uk.ac.manchester.tornado.api.options.RuntimeFlags;
import uk.ac.manchester.tornado.api.runtime.TornadoRuntimeProvider;

/** One thread plays the game and owns the GPU. The page that came last holds the controls; the others watch. */
@ApplicationScoped
public class Arcade {

    private static final Logger LOG = Logger.getLogger("Demo");
    private static final long MEMORY = 1536L << 20; // bytes of the GPU: leave the rest to others
    private static final long FRAME = 1_000_000_000L / 60; // ns
    private static final long TIC = 1_000_000_000L / Game.TICS;

    public record Status(boolean ready, String problem, String doing, String device, String glare, double millis, double gameMillis, List<String> levels, int skill, int look, boolean network, boolean alone) {
    }

    /** Beside the picture: all that the page draws or plays itself. */
    public record News(String level, int health, int armour, int ammo, String ammoKind, String weapon, boolean[] has, boolean[] keys, int kills, int monsters, int items, int allItems,
            int secrets, int allSecrets, int seconds, String message, String gun, String fire, float light, boolean moving, boolean hurt, boolean done, List<Game.Sound> sounds) {
    }

    interface Page {
        boolean ready();

        void picture(byte[] picture);

        void news(News news);
    }

    private final CopyOnWriteArrayList<Page> pages = new CopyOnWriteArrayList<>();
    private volatile Status status = new Status(false, "", "Starting", "", "", 0, 0, List.of(), 1, 0, false, false);
    private volatile long gpuMillis;
    private volatile boolean open = true;
    private volatile Wad wad;
    private Cleaner cleaner; // of the GPU thread
    private Thread thread;

    // from the page, guarded by this
    private int held;
    private int chosen = -1;
    private float turn;
    private float pitch;
    private boolean playing;
    private String wanted;
    private volatile int skill = 1;
    private volatile int look = Develop.NETWORK;
    private volatile boolean alone;

    @ConfigProperty(name = "wad")
    Optional<String> file;

    @ConfigProperty(name = "level")
    String first;

    void start(@Observes StartupEvent event) {
        thread = Thread.ofPlatform().name("gpu").daemon().start(() -> {
            try {
                run();
            } catch (InterruptedException e) {
                Thread.currentThread().interrupt();
            } catch (Throwable e) { // TornadoVM reports a missing GPU as an Error
                LOG.error("the demo has stopped", e);
                status = new Status(false, String.valueOf(e.getMessage()), "", "", "", 0, 0, List.of(), 1, 0, false, false);
            }
        });
    }

    void stop(@Observes ShutdownEvent event) throws InterruptedException {
        open = false;
        if (thread != null) {
            thread.join(3000);
        }
    }

    /** Null if it cannot run here: the game goes on without. */
    private static Cleaner cleaner() {
        try {
            if (JitnnRuntime.backend() == Backend.TORNADO) {
                var cleaner = Cleaner.trained();
                cleaner.warmUp();
                return cleaner;
            }
            LOG.warn("jitNN found no GPU, so there is no network");
        } catch (IOException | RuntimeException | Error e) {
            LOG.warnf("no network: %s", e);
        }
        return null;
    }

    private void doing(String what) {
        status = new Status(false, "", what, "", "", 0, 0, List.of(), 1, 0, false, false);
    }

    private void run() throws Exception {
        TornadoRuntimeProvider.setProperty(RuntimeFlags.DEVICE_MEMORY, MEMORY); // before the first plan
        Eye.backend(); // before jitNN looks for a GPU
        var path = file.filter(f -> !f.isBlank()).map(Path::of).orElse(null);
        wad = new Wad(path != null ? path : Data.freedoom(percent -> doing("Fetching Freedoom, once: " + percent + "%")));
        var levels = wad.names("E").stream().filter(n -> n.matches("E[1-4]M[1-9]")).distinct().sorted().toList();
        doing("Compiling for the GPU. The first time takes a while");
        String name = levels.contains(first) ? first : levels.getFirst();
        cleaner = cleaner();
        if (cleaner == null) {
            look = Develop.CLEAN;
        }
        Game last = null;
        while (open) {
            var level = new Level(wad, name);
            var game = new Game(level, skill);
            if (last != null) {
                game.carry(last);
            }
            var scene = new Scene(wad, level, game);
            try (var eye = Eye.open(scene, game)) {
                if (cleaner != null) {
                    eye.look(cleaner); // compiled before anybody waits for it
                }
                if (gpuMillis == 0) {
                    gpuMillis = Start.millis();
                    LOG.infof("the GPU answers after %d ms: %s, glare with %s", gpuMillis, eye.device(), eye.fourier.label);
                }
                String next = play(game, scene, eye, levels);
                last = game.ending != null && next.equals(following(name, game.ending, levels)) ? game : null;
                name = next;
            }
        }
    }

    /** @return the next level */
    private String play(Game game, Scene scene, Eye eye, List<String> levels) throws InterruptedException {
        var bytes = ByteBuffer.allocate(4 * Eye.WIDTH * Eye.HEIGHT).order(ByteOrder.LITTLE_ENDIAN);
        String name = game.level.name;
        String device = eye.device();
        var pilot = new Pilot(game);
        long due = System.nanoTime();
        double gameMillis = 0;
        double millis = 0;
        int frame = 0;
        boolean trigger = true;
        int ended = 0; // frames since the level was over
        while (open) {
            status = new Status(true, "", "", device, eye.fourier.label, millis, gameMillis, levels, skill, look, cleaner != null, alone);
            if (pages.isEmpty()) {
                Thread.sleep(20);
                due = System.nanoTime();
                continue;
            }
            long start = System.nanoTime();
            boolean moves;
            synchronized (this) {
                if (wanted != null) {
                    String next = wanted;
                    wanted = null;
                    return next;
                }
                moves = (playing || alone) && game.ending == null;
            }
            if (!moves) {
                due = start;
            }
            due = Math.max(due, start - 4 * TIC); // after a pause, do not hurry
            while (due <= start && moves) {
                var input = alone ? pilot.input() : input();
                if (game.player.health <= 0 && (input.use() || alone && ++ended > 3 * Game.TICS)) {
                    return name;
                }
                game.tic(input);
                if (alone && game.tics > 180 * Game.TICS) {
                    game.ending = "exit"; // it has lost its way
                }
                moves = game.ending == null;
                due += TIC;
            }
            if (game.ending != null) {
                var input = input();
                boolean on = input.fire() || input.use();
                if (on && !trigger && ended > 30 || alone && ended > 240) { // a new press, and not by accident
                    return following(name, game.ending, levels);
                }
                ended++;
                trigger = on;
            }
            scene.show(game, moves ? 1 - Math.clamp((due - start) / (float) TIC, 0, 1) : 1, eye, frame++, look);
            long shown = System.nanoTime();
            eye.look(look == Develop.NETWORK ? cleaner : null);
            long seen = System.nanoTime();
            gameMillis += ((shown - start) / 1e6 - gameMillis) * 0.05;
            millis += ((seen - shown) / 1e6 - millis) * 0.05;
            var news = news(game, eye);
            byte[] picture = null;
            for (var page : pages) {
                page.news(news);
                if (page.ready()) {
                    if (picture == null) {
                        bytes.asIntBuffer().put(eye.picture.toHeapArray());
                        picture = bytes.array().clone();
                    }
                    page.picture(picture);
                }
            }
            long rest = FRAME - (System.nanoTime() - start);
            if (rest > 0) {
                Thread.sleep(rest / 1_000_000, (int) (rest % 1_000_000));
            }
        }
        return name;
    }

    static String following(String name, String ending, List<String> levels) {
        int episode = name.charAt(1) - '0';
        int map = name.charAt(3) - '0';
        String next;
        if (ending.startsWith("secret")) {
            next = "E" + episode + "M9";
        } else if (map == 9) {
            next = "E" + episode + "M" + new int[] {4, 6, 7, 3}[episode - 1];
        } else if (map == 8) {
            next = "E" + (episode + 1) + "M1";
        } else {
            next = "E" + episode + "M" + (map + 1);
        }
        return levels.contains(next) ? next : levels.getFirst();
    }

    private static News news(Game game, Eye eye) {
        String kind = game.ammoKind();
        var gun = game.gun();
        // how light it is where the player stands: the page darkens the gun with it
        float light = 0;
        int count = 0;
        for (int y = Eye.HEIGHT * 3 / 4; y < Eye.HEIGHT; y += 16) {
            for (int x = Eye.WIDTH / 4; x < Eye.WIDTH * 3 / 4; x += 16) {
                int dot = eye.picture.get(y * Eye.WIDTH + x);
                light += ((dot & 0xff) + (dot >> 8 & 0xff) + (dot >> 16 & 0xff)) / 765f;
                count++;
            }
        }
        return new News(game.level.name, game.player.health, game.armour, kind == null ? -1 : game.ammo.get(kind), kind, game.weaponName(), game.has, game.keys, game.kills, game.monsters, game.items,
                game.allItems, game.secrets, game.allSecrets, game.tics / Game.TICS, game.message, gun[0], gun[1], light / count,
                Math.abs(game.player.vx) + Math.abs(game.player.vy) > 1, game.hurt > 0, game.ending != null, new ArrayList<>(game.hear()));
    }

    private synchronized Game.Input input() {
        var now = new Game.Input(is(0), is(1), is(2), is(3), is(4), is(5), is(6), turn, pitch, chosen);
        turn = 0;
        pitch = 0;
        chosen = -1;
        return now;
    }

    private boolean is(int bit) {
        return (held >> bit & 1) != 0;
    }

    /** What the page holds down, and how far the mouse went since it last told. */
    synchronized void control(Page from, int buttons, int weapon, float right, float down) {
        if (!pages.isEmpty() && pages.getLast() == from && Float.isFinite(right) && Float.isFinite(down)) {
            held = buttons;
            playing = is(7);
            turn += Math.clamp(right, -3, 3);
            pitch += Math.clamp(down, -1, 1);
            if (weapon >= 0) {
                chosen = weapon;
            }
        }
    }

    synchronized void go(String level, int skill) {
        if (status.levels.contains(level) && skill >= 0 && skill <= 2) {
            this.skill = skill;
            wanted = level;
        }
    }

    /** @param alone whether the computer holds the controls */
    void alone(boolean alone) {
        this.alone = alone;
    }

    void look(int look) {
        if (look >= Develop.CLEAN && look <= (status.network ? Develop.NETWORK : Develop.CLASSIC)) {
            this.look = look;
        }
    }

    synchronized void watch(Page page) {
        release();
        pages.add(page);
    }

    synchronized void leave(Page page) {
        if (!pages.isEmpty() && pages.getLast() == page) {
            release();
        }
        pages.remove(page);
    }

    private void release() {
        held = 0;
        playing = false;
        turn = 0;
        pitch = 0;
    }

    /** From the start of the JVM to the first picture of the GPU; 0 until then. */
    long gpuMillis() {
        return gpuMillis;
    }

    Status status() {
        return status;
    }

    /** Null until it is there. */
    Wad wad() {
        return wad;
    }
}
