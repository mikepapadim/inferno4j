# Inferno4j

An old-school shooter with new light. Every picture is ray traced on the GPU: lamps throw shadows, a fireball lights up the corridor it
flies through, and light goes around corners. You play it on a web page.

It is all Java, in one process: the rays, the neural network that cleans them, the game, the server. [TornadoVM](https://github.com/beehive-lab/TornadoVM) compiles the rays for
the GPU while the program runs, the network is made and trained with [jitNN](https://github.com/beestream-ai/jitNN), and a [Quarkus](https://quarkus.io) server puts the game on a page. The 36 levels, with their monsters and
sounds, are from [Freedoom](https://freedoom.github.io), a free game.

![A walk through a level; lamps and shots light up the rooms](media/inferno4j.gif)

[The video, with sound](media/inferno4j.mp4)

<p><img src="src/main/resources/META-INF/resources/logos/tornadovm.png" height="44" alt="TornadoVM"> &nbsp; <img src="src/main/resources/META-INF/resources/logos/jitnn.svg" height="44" alt="jitNN"> &nbsp; <img src="src/main/resources/META-INF/resources/logos/quarkus.svg" height="44" alt="Quarkus"> &nbsp; <img src="src/main/resources/META-INF/resources/logos/jbang.png" height="44" alt="JBang"></p>

## Run it

With [JBang](https://www.jbang.dev), without cloning anything:

```bash
jbang inferno@mikepapadim/inferno4j
```

Or from a clone:

```bash
git clone https://github.com/mikepapadim/inferno4j && cd inferno4j
jbang inferno
```

Then open http://localhost:8095. The first start fetches Freedoom, 24 MB, into `~/.cache/inferno4j`, and compiles for the GPU, which can
take 15 seconds. TornadoVM comes from Maven Central; there is no SDK to install.

You need one of these, with 2 GB of free memory for the GPU. JBang fetches JDK 25 if you do not have it.

- **Linux** x86-64, an NVIDIA GPU with its driver, and the CUDA toolkit 12.6 or newer
- **Mac** with Apple silicon. Nothing else to install: TornadoVM compiles the rays for Metal

`PORT` changes the port, `LEVEL=E2M1` the first level, and `WAD=/path/to/file.wad` plays another file with levels named like that. The server
listens on localhost only.

### Start faster with Leyden

```bash
./run.sh
```

The first run builds the demo and records an [AOT cache](https://openjdk.org/jeps/514). Later runs start from that cache. It needs
JDK 25 on the `PATH` or in `JAVA_HOME`. `./run.sh --plain` starts without the cache.

| Median of 5 starts, RTX 3070, JDK 25.0.2 | Without | With |
|---|---:|---:|
| The page answers | 0.42 s | 0.12 s |
| The first picture is there | 3.85 s | 2.84 s |

| Median of 5 starts, Apple M4 Pro, JDK 25.0.5 | Without | With |
|---|---:|---:|
| The page answers | 0.35 s | 0.14 s |
| The first picture is there | 1.73 s | 1.26 s |

### cuFFTDx in CUDA Tile kernels

Bright things glow. That is a convolution with a picture as large as the screen, done with Fourier transforms. With CUDA 13.5 and NVIDIA's
MathDx, they run in CUDA Tile kernels that are written in Java and have cuFFTDx linked in. `scripts/install-mathdx.sh` installs both
under `~/.inferno4j`, about 1 GB, and leaves the CUDA of the system alone. Without them the demo uses cuFFT. On a Mac, the transforms run in
kernels that are plain Java. The page says which one runs.

## Play

| | |
|---|---|
| <kbd>W</kbd> <kbd>A</kbd> <kbd>S</kbd> <kbd>D</kbd>, <kbd>Shift</kbd> | move, run |
| mouse, or <kbd>←</kbd> <kbd>→</kbd> | look |
| click, or <kbd>Ctrl</kbd> | fire |
| <kbd>Space</kbd> or <kbd>E</kbd> | open doors, press switches |
| <kbd>1</kbd> to <kbd>6</kbd> | weapons |
| <kbd>G</kbd> | GPU use |
| <kbd>Esc</kbd> | pause |

Below the picture you choose a level by its plan, how hard it is, and the light: cleaned by the network or by a
filter, not cleaned, or flat, one brightness for each room. **Let it play** gives the controls to the computer, which is not very good at it. **Show the code** shows the kernels.

**GPU use** shows how busy the GPU is, for all programs and for this game alone, with memory, power and heat. Java asks NVIDIA's NVML for it, the
library behind `nvidia-smi`, through the [Foreign Function API](https://openjdk.org/jeps/454), in [`Meter`](src/main/java/demo/app/Meter.java). There is no such button on a Mac.

## How it works

[Watch the video with sound](https://mikepapadim.github.io/java-gpu-ai-demos/#inferno4j) (48 s), or look at one scene in the four kinds of light:

![The same scene with flat light, with grainy ray traced light, cleaned by the filter, and cleaned by the network](media/stages.jpg)

1. **The rays** are in [`Trace`](src/main/java/demo/app/Trace.java), a kernel in plain Java. For each of 960 x 544 dots, one ray finds what is
   seen, one looks for a lamp, and one goes off in any direction to fetch the light from there. They walk over a grid of 64 x 64 units.
2. **The cleaning** is in [`Develop`](src/main/java/demo/app/Develop.java). Three rays leave a picture full of grain. Each dot is found again in
   the frame before, so that light adds up over time. Then it is averaged with others on the same surface, in four rounds that reach further
   each time.
3. **The network** is in [`Cleaner`](src/main/java/demo/app/Cleaner.java), 187,000 weights in jitNN. Four rounds are too much for the edge of a
   shadow, and too little averaging leaves grain. It looks at a small summary of the picture, says for each spot how much to take of each
   round, and corrects the brightness.
4. **The glow** is in [`Glare`](src/main/java/demo/app/Glare.java), as CUDA Tile kernels, for cuFFT, and in plain Java
   for any GPU.
5. **The plan** in [`Eye`](src/main/java/demo/app/Eye.java) joins all of it. On an RTX 3070 it takes about 12 ms a picture, and about 5 ms
   with the filter instead of the network; on an Apple M4 Pro, about 10 and 8 ms. Only the
   things that move go to the GPU, and only the finished picture comes back.
6. **The game** in [`Game`](src/main/java/demo/app/Game.java) and [`Machines`](src/main/java/demo/app/Machines.java) runs on the CPU, 35 times a
   second: walking, shooting, monsters, doors, lifts. It was written for this demo and is simpler than the engines you may know: there are no
   saved games and no music, a few special lines do nothing, and monsters do not fight each other.

### Does the network help?

Yes, and most where the light is youngest: after a turn, or when a lamp goes on. This is how far the picture is from one that was averaged over
400 frames, in 1/255 of full brightness, in four levels that the network never saw while it learned:

| Frames of light so far | Not cleaned | Filter | Network |
|---|---:|---:|---:|
| 1 to 3 | 11.8 | 4.9 | **2.9** |
| 4 to 11 | 9.1 | 3.5 | **2.6** |
| 12 to 25 | 7.3 | 2.9 | **2.4** |

[`Training`](src/main/java/demo/app/Training.java) teaches it with frames of the other 32 levels, in 11 minutes on an RTX 3070. To do it again, after
`./run.sh` has built the demo: `PLACES=6 STEPS=7000 java -Xmx14g -jar target/quarkus-app/quarkus-run.jar --train`. It writes `cleaner.safetensors`,
which belongs in `src/main/resources`.

`./mvnw package` runs the tests: all 36 levels are played at random, cuFFTDx and the Java kernels have to give the same picture as cuFFT, the
rays have to meet the walls that the bullets of the game meet, and the network has to beat the filter in a level that it did not learn from.

## Licence

[Apache License 2.0](LICENSE). [NOTICE](NOTICE) has the licence of Freedoom and says where the logos are from. This project is not affiliated
with Freedoom or with any maker of games.
