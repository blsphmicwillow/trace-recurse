//! Tiny pixel-art faces drawn from 12×12 bitmaps out of square UI nodes. They give the
//! AI's taunts an expression.

use bevy::prelude::*;
use game_core::taunt::Mood;

const COOL: [&str; 12] = [
    "....####....",
    "..##....##..",
    ".#........#.",
    ".#........#.",
    "#.########.#",
    "#.###..###.#",
    "#..........#",
    "#..........#",
    ".#.....##.#.",
    ".#..###...#.",
    "..##....##..",
    "....####....",
];
const GRIN: [&str; 12] = [
    "....####....",
    "..##....##..",
    ".#........#.",
    ".#..#..#..#.",
    "#...#..#...#",
    "#..........#",
    "#.########.#",
    "#.#......#.#",
    ".#.######.#.",
    ".#........#.",
    "..##....##..",
    "....####....",
];
const WINK: [&str; 12] = [
    "....####....",
    "..##....##..",
    ".#........#.",
    ".#..#.....#.",
    "#...#..###.#",
    "#..........#",
    "#..........#",
    "#.#......#.#",
    ".#.######.#.",
    ".#........#.",
    "..##....##..",
    "....####....",
];
const LAUGH: [&str; 12] = [
    "....####....",
    "..##....##..",
    ".#........#.",
    ".#..#..#..#.",
    "#..#.##.#..#",
    "#..........#",
    "#.########.#",
    "#.########.#",
    ".#.######.#.",
    ".#..####..#.",
    "..##....##..",
    "....####....",
];

fn bitmap(mood: Mood) -> &'static [&'static str; 12] {
    match mood {
        Mood::Cool => &COOL,
        Mood::Grin => &GRIN,
        Mood::Wink => &WINK,
        Mood::Laugh => &LAUGH,
    }
}

/// Spawn a face under `parent`, each bitmap pixel drawn `pixel` logical px wide.
pub fn spawn_face(commands: &mut Commands, parent: Entity, mood: Mood, pixel: f32, color: Color) {
    let face = commands
        .spawn((
            Node {
                flex_direction: FlexDirection::Column,
                flex_shrink: 0.0,
                ..default()
            },
            ChildOf(parent),
        ))
        .id();
    for row in bitmap(mood) {
        let r = commands.spawn((Node::default(), ChildOf(face))).id();
        for ch in row.chars() {
            let fill = if ch == '#' { color } else { Color::NONE };
            commands.spawn((
                Node {
                    width: px(pixel),
                    height: px(pixel),
                    ..default()
                },
                BackgroundColor(fill),
                ChildOf(r),
            ));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bitmaps_are_square_and_symmetric_outline() {
        for m in [Mood::Cool, Mood::Grin, Mood::Wink, Mood::Laugh] {
            let b = bitmap(m);
            assert!(b.iter().all(|r| r.len() == 12), "{m:?}");
            assert_eq!(b[0], b[11], "{m:?} outline");
        }
    }
}
