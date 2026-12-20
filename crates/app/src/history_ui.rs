//! Reusable move-history widget for turn-based games: a win-probability graph (one bar per
//! move, coloured by classification) above numbered round cards, with first/prev/next/last
//! navigation buttons and arrow-key support.

use crate::theme::*;
use bevy::picking::hover::Hovered;
use bevy::prelude::*;
use bevy::ui_widgets::Button;
use game_core::analysis::MoveClass;

/// What the widget needs to know about one completed move.
pub struct HistoryEntry {
    /// Short move text, e.g. "C4" or "Nf3".
    pub label: String,
    pub by_human: bool,
    /// `None` while the move is still being analysed.
    pub class: Option<MoveClass>,
    /// Human win probability after the move, if analysed (and not hidden).
    pub human_win: Option<f32>,
}

/// Container the widget rebuilds into. Spawn it with [`history_panel`].
#[derive(Component)]
pub struct HistoryRoot;

/// Navigation targets, resolved by each screen against its own move count.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Nav {
    First,
    Prev,
    Next,
    Last,
}

impl Nav {
    /// New view index for `len` moves, from the current view (`None` = live position).
    pub fn apply(self, view: Option<usize>, len: usize) -> Option<usize> {
        if len == 0 {
            return None;
        }
        let cur = view.unwrap_or(len); // live = "after the last move"
        let next = match self {
            Nav::First => 0,
            Nav::Prev => cur.saturating_sub(1),
            Nav::Next => cur + 1,
            Nav::Last => len,
        };
        (next < len).then_some(next)
    }

    pub fn from_keys(keys: &ButtonInput<KeyCode>) -> Option<Nav> {
        if keys.just_pressed(KeyCode::ArrowLeft) {
            Some(Nav::Prev)
        } else if keys.just_pressed(KeyCode::ArrowRight) {
            Some(Nav::Next)
        } else if keys.just_pressed(KeyCode::Home) {
            Some(Nav::First)
        } else if keys.just_pressed(KeyCode::End) {
            Some(Nav::Last)
        } else {
            None
        }
    }
}

pub fn history_panel() -> impl Bundle {
    (
        card(),
        children![
            (
                Node {
                    column_gap: px(6),
                    align_items: AlignItems::Center,
                    ..default()
                },
                children![
                    (
                        mono("Move history", 13.0, MUTED),
                        Node {
                            flex_grow: 1.0,
                            ..default()
                        }
                    ),
                    icon_button(UiAction::HistoryNav(Nav::First), icons::FIRST),
                    icon_button(UiAction::HistoryNav(Nav::Prev), icons::PREV),
                    icon_button(UiAction::HistoryNav(Nav::Next), icons::NEXT),
                    icon_button(UiAction::HistoryNav(Nav::Last), icons::LAST),
                ],
            ),
            (scroll_area(), HistoryRoot),
        ],
    )
}

const GRAPH_H: f32 = 52.0;

/// Rebuild the widget's contents. Call only when the history or selection changed.
pub fn rebuild(
    commands: &mut Commands,
    root: Entity,
    entries: &[HistoryEntry],
    selected: Option<usize>,
    human_first: bool,
) {
    commands.entity(root).despawn_children();
    if entries.is_empty() {
        commands.spawn((text("No moves yet.", 13.0, MUTED), ChildOf(root)));
        return;
    }

    // Win-probability graph with a 50% guide line.
    let graph = commands
        .spawn((
            Node {
                height: px(GRAPH_H),
                min_width: px(0),
                flex_shrink: 0.0,
                align_items: AlignItems::End,
                column_gap: px(2),
                padding: UiRect::horizontal(px(4)),
                border: UiRect::bottom(px(1)),
                ..default()
            },
            BorderColor::all(LINE),
            ChildOf(root),
        ))
        .id();
    commands.spawn((
        Node {
            position_type: PositionType::Absolute,
            left: px(0),
            right: px(0),
            top: px(GRAPH_H / 2.0),
            height: px(1),
            ..default()
        },
        BackgroundColor(MUTED.with_alpha(0.3)),
        ChildOf(graph),
    ));
    for (i, e) in entries.iter().enumerate() {
        let h = e.human_win.map_or(3.0, |p| (p * GRAPH_H).max(3.0));
        // Screen-time style bars: grey, the selected one white, mistakes red.
        let color = match e.class {
            _ if selected == Some(i) => TEXT,
            Some(c) if class_color(c) == RED => RED,
            Some(_) => Color::srgb(0.30, 0.30, 0.30),
            None => INSET,
        };
        commands.spawn((
            Button,
            Hovered::default(),
            UiAction::Inspect(i),
            Node {
                // Bars share the width (max 14 px) so long games never widen the panel.
                flex_grow: 1.0,
                flex_basis: px(0),
                min_width: px(1),
                max_width: px(14),
                height: px(h),
                border_radius: BorderRadius::top(px(3)),
                ..default()
            },
            BackgroundColor(color),
            BorderColor::all(Color::WHITE),
            ChildOf(graph),
        ));
    }

    // Round cards: one per pair of moves, the human's entry shown in their colour.
    let cards = commands
        .spawn((
            Node {
                flex_wrap: FlexWrap::Wrap,
                column_gap: px(6),
                row_gap: px(6),
                ..default()
            },
            ChildOf(root),
        ))
        .id();
    let offset = usize::from(!human_first); // AI moved first: its move opens round 1
    let rounds = (entries.len() + offset).div_ceil(2);
    for round in 0..rounds {
        let card = commands
            .spawn((
                Node {
                    flex_direction: FlexDirection::Column,
                    padding: UiRect::all(px(5)),
                    row_gap: px(3),
                    width: px(176),
                    border_radius: BorderRadius::all(px(14)),
                    ..default()
                },
                BackgroundColor(INSET),
                ChildOf(cards),
            ))
            .id();
        commands.spawn((
            mono(format!("{:02}", round + 1), 10.0, FAINT),
            ChildOf(card),
        ));
        for slot in 0..2 {
            let Some(i) = (round * 2 + slot).checked_sub(offset) else {
                continue;
            };
            let Some(e) = entries.get(i) else { continue };
            spawn_entry(commands, card, i, e, selected == Some(i));
        }
    }
}

fn spawn_entry(
    commands: &mut Commands,
    parent: Entity,
    i: usize,
    e: &HistoryEntry,
    selected: bool,
) {
    let class_text = e.class.map_or("analysing", |c| c.name());
    let color = e.class.map_or(MUTED, class_color);
    commands.spawn((
        Button,
        Hovered::default(),
        UiAction::Inspect(i),
        Node {
            column_gap: px(5),
            align_items: AlignItems::Center,
            padding: UiRect::axes(px(4), px(2)),
            border_radius: BorderRadius::all(px(4)),
            ..default()
        },
        BackgroundColor(if selected { BUTTON_HOVER } else { Color::NONE }),
        ChildOf(parent),
        children![
            (
                Node {
                    width: px(8),
                    height: px(8),
                    border_radius: BorderRadius::MAX,
                    ..default()
                },
                BackgroundColor(if e.by_human { HUMAN } else { AI })
            ),
            mono_cased(format!("{:<6}", e.label), 12.0, TEXT),
            mono(class_text, 11.0, color),
        ],
    ));
}

#[cfg(test)]
mod tests {
    use super::Nav;

    #[test]
    fn navigation_clamps_and_returns_to_live() {
        assert_eq!(Nav::Prev.apply(None, 5), Some(4));
        assert_eq!(Nav::Prev.apply(Some(0), 5), Some(0));
        assert_eq!(Nav::Next.apply(Some(4), 5), None);
        assert_eq!(Nav::First.apply(None, 5), Some(0));
        assert_eq!(Nav::Last.apply(Some(1), 5), None);
        assert_eq!(Nav::Prev.apply(None, 0), None);
    }
}
