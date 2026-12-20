//! Shared animation framework: easing curves, interruptible tweens, tween sequences,
//! damped springs and blending, all driven by elapsed time (never frame counts).
//!
//! Display values animate; the data they show never does. Interrupting a tween retargets it
//! from its current visual value, so nothing snaps back.

use bevy::prelude::*;

/// Motion preferences (spec §13 accessibility).
#[derive(Resource, Clone, Copy, Debug)]
pub struct Motion {
    /// Multiplies animation speed: 2.0 = twice as fast.
    pub speed: f32,
    /// Skip decorative motion: tweens complete instantly.
    pub reduced: bool,
    pub trails: bool,
}

impl Default for Motion {
    fn default() -> Self {
        Self { speed: 1.0, reduced: false, trails: true }
    }
}

impl Motion {
    /// Scaled duration in seconds for a design default given in milliseconds.
    pub fn dur(&self, ms: f32) -> f32 {
        if self.reduced { 0.0 } else { ms / 1000.0 / self.speed.max(0.05) }
    }
}

/// Design-default durations in milliseconds.
pub mod durations {
    pub const BUTTON: f32 = 110.0;
    pub const HOVER: f32 = 140.0;
    pub const PIECE: f32 = 170.0;
    pub const PANEL: f32 = 240.0;
    pub const SCREEN: f32 = 280.0;
    pub const STAT: f32 = 220.0;
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Ease {
    Linear,
    Smoothstep,
    CubicIn,
    CubicOut,
    CubicInOut,
    QuinticIn,
    QuinticOut,
    QuinticInOut,
}

impl Ease {
    pub fn apply(self, t: f32) -> f32 {
        let t = t.clamp(0.0, 1.0);
        match self {
            Ease::Linear => t,
            Ease::Smoothstep => t * t * (3.0 - 2.0 * t),
            Ease::CubicIn => t * t * t,
            Ease::CubicOut => 1.0 - (1.0 - t).powi(3),
            Ease::CubicInOut => {
                if t < 0.5 {
                    4.0 * t * t * t
                } else {
                    1.0 - (-2.0 * t + 2.0).powi(3) / 2.0
                }
            }
            Ease::QuinticIn => t.powi(5),
            Ease::QuinticOut => 1.0 - (1.0 - t).powi(5),
            Ease::QuinticInOut => {
                if t < 0.5 {
                    16.0 * t.powi(5)
                } else {
                    1.0 - (-2.0 * t + 2.0).powi(5) / 2.0
                }
            }
        }
    }
}

/// Values that can be interpolated.
pub trait Lerp: Copy {
    fn lerp_to(self, to: Self, t: f32) -> Self;
}

impl Lerp for f32 {
    fn lerp_to(self, to: f32, t: f32) -> f32 {
        self + (to - self) * t
    }
}

impl Lerp for Vec2 {
    fn lerp_to(self, to: Vec2, t: f32) -> Vec2 {
        self.lerp(to, t)
    }
}

impl Lerp for Color {
    fn lerp_to(self, to: Color, t: f32) -> Color {
        // Linear-light mixing avoids muddy midpoints.
        let (a, b) = (self.to_linear(), to.to_linear());
        Color::LinearRgba(LinearRgba::new(a.red.lerp_to(b.red, t), a.green.lerp_to(b.green, t), a.blue.lerp_to(b.blue, t), a.alpha.lerp_to(b.alpha, t)))
    }
}

/// Weighted blend of two animated values (animation blending).
pub fn blend<T: Lerp>(a: T, b: T, weight: f32) -> T {
    a.lerp_to(b, weight.clamp(0.0, 1.0))
}

/// Interruptible tween.
#[derive(Clone, Copy, Debug)]
pub struct Tween<T: Lerp> {
    pub from: T,
    pub to: T,
    pub elapsed: f32,
    pub duration: f32,
    pub ease: Ease,
}

impl<T: Lerp> Tween<T> {
    pub fn settled(v: T) -> Self {
        Self { from: v, to: v, elapsed: 0.0, duration: 0.0, ease: Ease::Linear }
    }
    pub fn value(&self) -> T {
        if self.duration <= 0.0 {
            return self.to;
        }
        self.from.lerp_to(self.to, self.ease.apply(self.elapsed / self.duration))
    }
    pub fn done(&self) -> bool {
        self.elapsed >= self.duration
    }
    pub fn tick(&mut self, dt: f32) -> T {
        self.elapsed = (self.elapsed + dt).min(self.duration.max(0.0));
        self.value()
    }
    /// Start a new transition from wherever the animation currently is.
    pub fn retarget(&mut self, to: T, duration: f32, ease: Ease) {
        *self = Self { from: self.value(), to, elapsed: 0.0, duration, ease };
    }
}

/// Tweens played one after another.
#[derive(Clone, Debug)]
pub struct Sequence<T: Lerp> {
    pub steps: Vec<Tween<T>>,
    pub index: usize,
}

impl<T: Lerp> Sequence<T> {
    /// Build from a start value and (target, duration, ease) keyframes.
    pub fn new(start: T, keys: &[(T, f32, Ease)]) -> Self {
        let mut from = start;
        let steps = keys
            .iter()
            .map(|&(to, duration, ease)| {
                let t = Tween { from, to, elapsed: 0.0, duration, ease };
                from = to;
                t
            })
            .collect();
        Self { steps, index: 0 }
    }
    pub fn tick(&mut self, mut dt: f32) -> T {
        let last = self.steps.len().saturating_sub(1);
        while let Some(step) = self.steps.get_mut(self.index) {
            let left = step.duration - step.elapsed;
            if dt < left || self.index == last {
                return step.tick(dt);
            }
            step.elapsed = step.duration;
            dt -= left.max(0.0);
            self.index += 1;
        }
        self.steps.last().map(|s| s.to).expect("sequence has steps")
    }
    pub fn done(&self) -> bool {
        self.index + 1 >= self.steps.len() && self.steps.last().is_none_or(|s| s.done())
    }
}

/// Critically-dampable spring (frame-rate independent via fixed internal substeps).
#[derive(Clone, Copy, Debug)]
pub struct Spring {
    pub value: f32,
    pub velocity: f32,
    pub target: f32,
    pub stiffness: f32,
    pub damping: f32,
}

impl Spring {
    pub fn new(value: f32) -> Self {
        Self { value, velocity: 0.0, target: value, stiffness: 170.0, damping: 26.0 }
    }
    pub fn tick(&mut self, dt: f32) -> f32 {
        const H: f32 = 1.0 / 240.0;
        let mut left = dt.min(0.25);
        while left > 0.0 {
            let h = left.min(H);
            let accel = self.stiffness * (self.target - self.value) - self.damping * self.velocity;
            self.velocity += accel * h;
            self.value += self.velocity * h;
            left -= h;
        }
        self.value
    }
    pub fn settled(&self) -> bool {
        (self.target - self.value).abs() < 1e-3 && self.velocity.abs() < 1e-3
    }
}

/// Vertical offset (negative = above) of a falling Connect Four disc `elapsed` seconds after
/// release from `height` px above its slot: gravity, then one small damped bounce.
/// Seconds (at speed 1) until a dropped disc hits, and the length of its bounce.
pub fn drop_times(height: f32) -> (f32, f32) {
    const G: f32 = 5200.0;
    let fall = (2.0 * height / G).sqrt();
    (fall, 0.18 * fall * 2.0)
}

pub fn drop_offset(elapsed: f32, height: f32, speed: f32) -> f32 {
    const G: f32 = 5200.0; // px/s²
    let t = elapsed * speed;
    let fall = (2.0 * height / G).sqrt();
    if t < fall {
        return -height + 0.5 * G * t * t;
    }
    let bounce_v = 0.18 * G * fall; // rebound speed after impact
    let up = bounce_v / G * 2.0;
    let tb = t - fall;
    if tb < up { -(bounce_v * tb - 0.5 * G * tb * tb) } else { 0.0 }
}

// ---------------------------------------------------------------- Bevy components

/// Animated background colour; set `tween.retarget` to change it smoothly.
#[derive(Component)]
pub struct AnimatedBg(pub Tween<Color>);

pub fn animate_bg(time: Res<Time>, mut q: Query<(&mut AnimatedBg, &mut BackgroundColor)>) {
    let dt = time.delta_secs();
    for (mut a, mut bg) in &mut q {
        if !a.0.done() || bg.0 != a.0.to {
            bg.0 = a.0.tick(dt);
        }
    }
}

/// Animated translation offset in px (pieces sliding, discs falling).
#[derive(Component)]
pub struct Slide(pub Tween<Vec2>);

pub fn animate_slide(time: Res<Time>, mut q: Query<(&mut Slide, &mut UiTransform)>) {
    let dt = time.delta_secs();
    for (mut s, mut tf) in &mut q {
        if s.0.done() && tf.translation == Val2::px(s.0.to.x, s.0.to.y) {
            continue;
        }
        let v = s.0.tick(dt);
        tf.translation = Val2::px(v.x, v.y);
    }
}

/// Full-screen fade used for screen transitions.
#[derive(Component)]
pub struct ScreenFade(pub Tween<f32>);

pub fn spawn_screen_fade(mut commands: Commands, motion: Res<Motion>) {
    commands.spawn((
        ScreenFade(Tween { from: 1.0, to: 0.0, elapsed: 0.0, duration: motion.dur(durations::SCREEN), ease: Ease::CubicOut }),
        Node { position_type: PositionType::Absolute, width: percent(100), height: percent(100), ..default() },
        BackgroundColor(crate::theme::BG),
        GlobalZIndex(100),
        bevy::picking::Pickable::IGNORE,
    ));
}

pub fn animate_screen_fade(mut commands: Commands, time: Res<Time>, mut q: Query<(Entity, &mut ScreenFade, &mut BackgroundColor)>) {
    for (e, mut f, mut bg) in &mut q {
        let a = f.0.tick(time.delta_secs());
        bg.0 = crate::theme::BG.with_alpha(a);
        if f.0.done() {
            commands.entity(e).despawn();
        }
    }
}

/// Pulsing opacity for "busy" indicators (AI thinking).
#[derive(Component)]
pub struct Pulse;

pub fn animate_pulse(time: Res<Time>, motion: Res<Motion>, mut q: Query<&mut BackgroundColor, With<Pulse>>) {
    let a = if motion.reduced { 1.0 } else { 0.55 + 0.45 * (time.elapsed_secs() * 5.0 * motion.speed).sin().abs() };
    for mut bg in &mut q {
        bg.0.set_alpha(a);
    }
}

pub struct AnimPlugin;

impl Plugin for AnimPlugin {
    fn build(&self, app: &mut App) {
        app.init_resource::<Motion>().add_systems(Update, (animate_bg, animate_slide, animate_screen_fade, animate_pulse));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn easings_hit_endpoints_and_are_monotonic() {
        use Ease::*;
        for e in [Linear, Smoothstep, CubicIn, CubicOut, CubicInOut, QuinticIn, QuinticOut, QuinticInOut] {
            assert!(e.apply(0.0).abs() < 1e-6 && (e.apply(1.0) - 1.0).abs() < 1e-6, "{e:?}");
            let mut prev = 0.0;
            for i in 1..=100 {
                let v = e.apply(i as f32 / 100.0);
                assert!(v >= prev - 1e-6, "{e:?} not monotonic");
                prev = v;
            }
        }
    }

    #[test]
    fn retarget_continues_from_current_value() {
        let mut t = Tween { from: 0.0, to: 100.0, elapsed: 0.0, duration: 1.0, ease: Ease::Linear };
        t.tick(0.5);
        t.retarget(0.0, 1.0, Ease::Linear);
        assert!((t.value() - 50.0).abs() < 1e-4, "no snap back");
        t.tick(0.5);
        assert!((t.value() - 25.0).abs() < 1e-4);
    }

    #[test]
    fn frame_rate_independent() {
        let mut a = Tween { from: 0.0, to: 1.0, elapsed: 0.0, duration: 0.3, ease: Ease::CubicOut };
        let mut b = a;
        for _ in 0..9 {
            a.tick(1.0 / 30.0); // 0.3 s at 30 fps
        }
        for _ in 0..43 {
            b.tick(1.0 / 144.0); // ~0.3 s at 144 fps
        }
        assert!((a.value() - b.value()).abs() < 0.01);
        let (mut s1, mut s2) = (Spring::new(0.0), Spring::new(0.0));
        s1.target = 1.0;
        s2.target = 1.0;
        for _ in 0..30 {
            s1.tick(1.0 / 60.0);
        }
        for _ in 0..72 {
            s2.tick(1.0 / 144.0);
        }
        assert!((s1.value - s2.value).abs() < 0.01);
    }

    #[test]
    fn sequence_runs_steps_in_order() {
        let mut s = Sequence::new(0.0, &[(10.0, 1.0, Ease::Linear), (0.0, 1.0, Ease::Linear)]);
        assert!((s.tick(0.5) - 5.0).abs() < 1e-4);
        assert!((s.tick(1.0) - 5.0).abs() < 1e-4); // 0.5 into the second step
        s.tick(1.0);
        assert!(s.done());
    }

    #[test]
    fn disc_lands_and_settles() {
        assert!((drop_offset(0.0, 300.0, 1.0) + 300.0).abs() < 1e-3);
        assert_eq!(drop_offset(2.0, 300.0, 1.0), 0.0);
        let fall = (2.0 * 300.0 / 5200.0f32).sqrt();
        assert!(drop_offset(fall + 0.02, 300.0, 1.0) < 0.0, "small bounce after impact");
    }
}
