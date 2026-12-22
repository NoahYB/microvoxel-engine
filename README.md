# Microvoxel Engine

A first-person farming game and the voxel engine under it, written in Rust on
[Bevy](https://bevyengine.org). The world is made of 12.5 cm voxels: dig up the
yard, cut a ditch from the river and let the water run in, then sow what you find.

![The farmhouse and yard](docs/farm.jpg)

| | |
| --- | --- |
| ![The river](docs/river.jpg) | ![The yard at night](docs/night.jpg) |

## Run it

You need a recent stable [Rust](https://rustup.rs) toolchain.

```bash
cargo run --release -p village_game
```

The first build compiles all of Bevy, so it takes a while.

## Controls

| Input | Action |
| --- | --- |
| Mouse, `WASD`, `Shift` | Look, walk, hurry |
| `Space` | Jump |
| Click | Dig, sow, harvest or pick up |
| `1`–`9` or wheel | Choose a hotbar slot |
| `Tab` or `I` | Open the satchel |
| `Q` | Put down what you hold |
| `Esc` | Menu: fog, render distance, time of day, style, camera |

## How it works

- **World** (`voxel.rs`, `voxel_world.rs`): 32×32×32 voxel chunks, generated from a
  procedural landscape with the farm, house and trees stamped into it.
- **Simulation** (`voxel_sim.rs`): streams chunks around the player and runs falling
  soil, flowing water and moisture.
- **Meshing** (`voxel_mesh.rs`): merged faces with ambient occlusion, several levels of
  detail, and grass and flowers built from quarter-voxel blocks.
- **Light** (`light.rs`, `soft_voxel.wesl`, `sky.wesl`): a full day and night, with
  shadows that soften the further they fall.

All of these are in `game/src`.

The rest of the repo is where it came from: `src` generates the original village scene,
and `blender` holds the scripts that model and bake the tower, farmhouse and piano.
The crates still carry their first names, `village` and `village_game`.

## Rendering without a window

`VILLAGE_SHOTS=<dir>` renders a set of views to a folder and quits. `VILLAGE_TIME`
(`0`–`24`, `dawn`, `noon`, `sunset`, `night`) sets the time of day, and `VILLAGE_STYLE`
(`clean`, `pixels`, `dots`) sets the paint style.

```bash
mkdir -p out/shots
VILLAGE_SHOTS=out/shots VILLAGE_TIME=sunset cargo run --release -p village_game
```

## Ideas

[ideas.md](ideas.md) covers where the game might go next.
