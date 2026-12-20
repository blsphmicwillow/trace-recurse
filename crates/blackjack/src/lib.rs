//! Blackjack: six decks, dealer stands on soft 17 and peeks for blackjack, blackjack pays
//! 3:2, double on any two cards (also after a split), one split per hand (split aces get
//! one card each), late surrender. The AI sees only what a player at the table sees:
//! its own cards, the dealer's upcard and every card already shown since the shuffle.

pub mod ev;
pub mod mc;

pub const DECKS: usize = 6;
pub const HANDS_PER_MATCH: u32 = 20;
pub const START_CHIPS: i32 = 1000;

/// Card 0..52: rank = i % 13 (0 = ace .. 12 = king), suit = i / 13.
pub type Card = u8;

/// Blackjack value 1..=10 (ace = 1).
pub fn value(c: Card) -> u8 {
    ((c % 13) + 1).min(10)
}

pub fn rank_name(c: Card) -> &'static str {
    ["A", "2", "3", "4", "5", "6", "7", "8", "9", "10", "J", "Q", "K"][(c % 13) as usize]
}

pub fn suit(c: Card) -> usize {
    (c / 13 % 4) as usize
}

/// (hard sum with aces as 1, contains an ace)
pub fn sum(cards: &[Card]) -> (u8, bool) {
    cards.iter().fold((0, false), |(s, a), &c| (s + value(c), a || value(c) == 1))
}

/// Best total: an ace counts 11 when that does not bust.
pub fn total(cards: &[Card]) -> u8 {
    let (s, a) = sum(cards);
    if a && s + 10 <= 21 { s + 10 } else { s }
}

pub fn is_soft(cards: &[Card]) -> bool {
    let (s, a) = sum(cards);
    a && s + 10 <= 21
}

pub fn is_blackjack(cards: &[Card]) -> bool {
    cards.len() == 2 && total(cards) == 21
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Action {
    Hit,
    Stand,
    Double,
    Split,
    Surrender,
}

impl Action {
    pub const ALL: [Action; 5] = [Action::Hit, Action::Stand, Action::Double, Action::Split, Action::Surrender];
    pub fn name(self) -> &'static str {
        match self {
            Action::Hit => "Hit",
            Action::Stand => "Stand",
            Action::Double => "Double",
            Action::Split => "Split",
            Action::Surrender => "Surrender",
        }
    }
}

#[derive(Clone, Debug, Default)]
pub struct Hand {
    pub cards: Vec<Card>,
    pub bet: i32,
    pub doubled: bool,
    pub surrendered: bool,
    pub from_split: bool,
    pub done: bool,
}

impl Hand {
    pub fn total(&self) -> u8 {
        total(&self.cards)
    }
    pub fn bust(&self) -> bool {
        self.total() > 21
    }
}

#[derive(Clone, Debug)]
pub struct Seat {
    pub hands: Vec<Hand>,
    pub active: usize,
    pub chips: i32,
}

impl Seat {
    fn new() -> Self {
        Seat { hands: Vec::new(), active: 0, chips: START_CHIPS }
    }
    pub fn hand(&self) -> Option<&Hand> {
        self.hands.get(self.active).filter(|h| !h.done)
    }
    pub fn playing(&self) -> bool {
        self.hand().is_some()
    }
}

/// What a seated player is allowed to know.
#[derive(Clone, Debug)]
pub struct View {
    pub cards: Vec<Card>,
    pub up: Card,
    /// Unseen cards per value (index 0 = ace .. 9 = ten-valued), hole card included.
    pub unseen: [u16; 10],
    pub can_double: bool,
    pub can_split: bool,
    pub can_surrender: bool,
}

impl View {
    pub fn legal(&self) -> Vec<Action> {
        Action::ALL
            .into_iter()
            .filter(|a| match a {
                Action::Hit | Action::Stand => true,
                Action::Double => self.can_double,
                Action::Split => self.can_split,
                Action::Surrender => self.can_surrender,
            })
            .collect()
    }
    /// Hi-Lo true count from the unseen composition.
    pub fn true_count(&self) -> f32 {
        true_count(&self.unseen)
    }
}

pub fn true_count(unseen: &[u16; 10]) -> f32 {
    let full = full_shoe();
    let seen = |i: usize| (full[i] - unseen[i]) as f32;
    let running = (1..6).map(seen).sum::<f32>() - seen(0) - seen(9);
    let decks_left = unseen.iter().map(|&x| x as f32).sum::<f32>() / 52.0;
    running / decks_left.max(0.25)
}

pub fn full_shoe() -> [u16; 10] {
    let d = DECKS as u16;
    let mut f = [4 * d; 10];
    f[9] = 16 * d;
    f
}

#[derive(Clone)]
pub struct Rng(pub u64);

impl Rng {
    pub fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }
    pub fn below(&mut self, n: u64) -> u64 {
        self.next_u64() % n
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Who {
    Human = 0,
    Ai = 1,
}

/// Table state. `shoe` order and the hole card are private: use `view` for decisions.
#[derive(Clone)]
pub struct Table {
    shoe: Vec<Card>,
    pos: usize,
    seen: [u16; 10],
    pub dealer: Vec<Card>,
    pub hole_revealed: bool,
    pub seats: [Seat; 2],
    /// AI seat plays too (competitor mode).
    pub versus: bool,
    pub hand_no: u32,
    rng: Rng,
}

impl Table {
    pub fn new(seed: u64, versus: bool) -> Self {
        let mut t = Table {
            shoe: Vec::new(),
            pos: 0,
            seen: [0; 10],
            dealer: Vec::new(),
            hole_revealed: false,
            seats: [Seat::new(), Seat::new()],
            versus,
            hand_no: 0,
            rng: Rng(seed),
        };
        t.shuffle();
        t
    }
    fn shuffle(&mut self) {
        self.shoe = (0..DECKS * 52).map(|i| (i % 52) as Card).collect();
        for i in (1..self.shoe.len()).rev() {
            let j = self.rng.below(i as u64 + 1) as usize;
            self.shoe.swap(i, j);
        }
        self.pos = 0;
        self.seen = [0; 10];
    }
    fn draw(&mut self, visible: bool) -> Card {
        let c = self.shoe[self.pos];
        self.pos += 1;
        if visible {
            self.show(c);
        }
        c
    }
    fn show(&mut self, c: Card) {
        self.seen[value(c) as usize - 1] += 1;
    }
    pub fn unseen(&self) -> [u16; 10] {
        let full = full_shoe();
        std::array::from_fn(|i| full[i] - self.seen[i])
    }
    pub fn cards_left(&self) -> usize {
        self.shoe.len() - self.pos
    }
    pub fn over(&self) -> bool {
        self.hand_no >= HANDS_PER_MATCH || self.seats[0].chips <= 0
    }
    /// Start a hand with the given bets. Returns false if the match is over.
    pub fn deal(&mut self, bets: [i32; 2]) -> bool {
        if self.over() {
            return false;
        }
        if self.cards_left() < DECKS * 52 / 4 {
            self.shuffle();
        }
        self.hand_no += 1;
        self.hole_revealed = false;
        let seats = if self.versus { 2 } else { 1 };
        for (s, &bet) in bets.iter().enumerate().take(seats) {
            self.seats[s].hands = vec![Hand { bet: bet.min(self.seats[s].chips).max(1), ..Default::default() }];
            self.seats[s].active = 0;
        }
        if !self.versus {
            self.seats[1].hands.clear();
        }
        for round in 0..2 {
            for s in 0..seats {
                let c = self.draw(true);
                self.seats[s].hands[0].cards.push(c);
            }
            let c = self.draw(round == 0);
            self.dealer.push(c);
        }
        if self.dealer.len() > 2 {
            self.dealer.drain(..self.dealer.len() - 2);
        }
        // Naturals end the hand at once; a dealer blackjack (peek) ends everyone's hand.
        let dealer_bj = is_blackjack(&self.dealer);
        for seat in self.seats.iter_mut().take(seats) {
            let h = &mut seat.hands[0];
            if dealer_bj || is_blackjack(&h.cards) {
                h.done = true;
            }
        }
        true
    }
    pub fn view(&self, who: Who) -> Option<View> {
        let seat = &self.seats[who as usize];
        let h = seat.hand()?;
        let two = h.cards.len() == 2;
        let pair = two && value(h.cards[0]) == value(h.cards[1]);
        let affordable = |extra: i32| seat.hands.iter().map(|h| h.bet).sum::<i32>() + extra <= seat.chips;
        Some(View {
            cards: h.cards.clone(),
            up: self.dealer[0],
            unseen: self.unseen(),
            can_double: two && affordable(h.bet),
            can_split: pair && seat.hands.len() == 1 && affordable(h.bet),
            can_surrender: two && seat.hands.len() == 1,
        })
    }
    /// Apply an action for the seat's active hand. Returns the drawn card, if any.
    pub fn act(&mut self, who: Who, a: Action) -> Option<Card> {
        let legal = self.view(who)?.legal();
        if !legal.contains(&a) {
            return None;
        }
        let s = who as usize;
        let i = self.seats[s].active;
        let mut drawn = None;
        match a {
            Action::Hit => {
                let c = self.draw(true);
                drawn = Some(c);
                let h = &mut self.seats[s].hands[i];
                h.cards.push(c);
                if h.total() >= 21 {
                    h.done = true;
                }
            }
            Action::Stand => self.seats[s].hands[i].done = true,
            Action::Double => {
                let c = self.draw(true);
                drawn = Some(c);
                let h = &mut self.seats[s].hands[i];
                h.cards.push(c);
                h.bet *= 2;
                h.doubled = true;
                h.done = true;
            }
            Action::Surrender => {
                let h = &mut self.seats[s].hands[i];
                h.surrendered = true;
                h.done = true;
            }
            Action::Split => {
                let (c1, c2) = (self.draw(true), self.draw(true));
                drawn = Some(c1);
                let h = &mut self.seats[s].hands[i];
                let moved = h.cards.pop().expect("pair");
                h.cards.push(c1);
                h.from_split = true;
                let aces = value(moved) == 1;
                let mut second = Hand { cards: vec![moved, c2], bet: h.bet, from_split: true, ..Default::default() };
                if aces {
                    h.done = true;
                    second.done = true;
                }
                if h.total() == 21 {
                    h.done = true;
                }
                if second.total() == 21 {
                    second.done = true;
                }
                self.seats[s].hands.push(second);
            }
        }
        self.advance(s);
        drawn
    }
    fn advance(&mut self, s: usize) {
        let seat = &mut self.seats[s];
        while seat.active < seat.hands.len() && seat.hands[seat.active].done {
            seat.active += 1;
        }
    }
    /// Skip seats whose opening hand was already finished by a natural.
    pub fn settle_naturals(&mut self) {
        for s in 0..2 {
            self.advance(s);
        }
    }
    pub fn players_done(&self) -> bool {
        !self.seats[0].playing() && !self.seats[1].playing()
    }
    pub fn reveal_hole(&mut self) {
        if !self.hole_revealed {
            self.hole_revealed = true;
            let c = self.dealer[1];
            self.show(c);
        }
    }
    /// Whether the dealer must still draw (only when some hand is still live).
    pub fn dealer_draws(&self) -> bool {
        let live = self.seats.iter().flat_map(|s| &s.hands).any(|h| !h.bust() && !h.surrendered && !(is_blackjack(&h.cards) && !h.from_split));
        live && total(&self.dealer) < 17
    }
    pub fn dealer_draw(&mut self) -> Card {
        let c = self.draw(true);
        self.dealer.push(c);
        c
    }
    /// Settle all hands; returns each seat's chip change.
    pub fn settle(&mut self) -> [i32; 2] {
        let d = total(&self.dealer);
        let dealer_bj = is_blackjack(&self.dealer);
        let mut delta = [0; 2];
        for (s, seat) in self.seats.iter_mut().enumerate() {
            for h in &seat.hands {
                let natural = is_blackjack(&h.cards) && !h.from_split;
                let won = if h.surrendered {
                    -h.bet / 2
                } else if natural && !dealer_bj {
                    h.bet * 3 / 2
                } else if dealer_bj {
                    if natural { 0 } else { -h.bet }
                } else if h.bust() {
                    -h.bet
                } else if d > 21 || h.total() > d {
                    h.bet
                } else if h.total() == d {
                    0
                } else {
                    -h.bet
                };
                delta[s] += won;
            }
            seat.chips += delta[s];
        }
        delta
    }
    pub fn clear(&mut self) {
        self.dealer.clear();
        for s in &mut self.seats {
            s.hands.clear();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn totals_and_blackjack() {
        assert_eq!(total(&[0, 12]), 21);
        assert!(is_blackjack(&[0, 12]));
        assert_eq!(total(&[0, 0, 8]), 21); // A A 9
        assert!(is_soft(&[0, 5]));
        assert_eq!(total(&[9, 5, 0]), 17); // 10 6 A hard
    }

    #[test]
    fn hands_play_out_and_chips_balance() {
        let mut t = Table::new(3, true);
        for _ in 0..HANDS_PER_MATCH {
            assert!(t.deal([10, 10]));
            t.settle_naturals();
            for who in [Who::Human, Who::Ai] {
                while let Some(v) = t.view(who) {
                    let a = ev::best_action(&v);
                    t.act(who, a);
                }
            }
            t.reveal_hole();
            while t.dealer_draws() {
                t.dealer_draw();
            }
            t.settle();
            t.clear();
        }
        assert!(t.over());
        assert!(!t.deal([10, 10]));
    }

    #[test]
    fn view_hides_the_hole_card() {
        let t = Table::new(9, false);
        let mut t = t;
        t.deal([10, 0]);
        let unseen = t.unseen();
        let seen: u16 = full_shoe().iter().zip(unseen).map(|(f, u)| f - u).sum();
        // Two player cards plus the upcard are known; the hole card is not.
        assert_eq!(seen, 3);
    }
}
