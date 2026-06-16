<!-- Mirror of .cursor/rules/rust/modules/35_state_machines_and_builders.mdc. Source of truth is the .mdc; do not delete it. -->
# 35 · State Machines & Builders

## Triggers

| Signal | Pattern |
|--------|---------|
| "Multiple states with different valid operations" | Enum FSM |
| "Prevent invalid state transitions at compile time" | Typestate |
| "Enforce required fields before construction" | Typestate builder |
| "State has state-specific data" | Enum with per-variant data |

## Team Preference

- Prefer state machine / typestate-builder modeling for workflow transitions when it makes invalid transitions impossible at compile time.
- Keep designs clarity-first: if typestate complexity exceeds the safety benefit, use a simpler explicit enum/FSM with strong tests.

---

## Guardrails (Where I Mess Up)

### Enum FSM — I Put All Data in All Variants

```rust
// WRONG: Options everywhere
enum Conn { Disconnected { socket: Option<Socket> }, Connected { socket: Option<Socket> } }

// CORRECT: State-specific data only
enum Conn { Disconnected, Connected { socket: Socket } }
```

**Rule**: Each variant holds ONLY data valid for that state. No `Option` for "maybe present."

### Typestate — I Break the Return Type Chain

```rust
// WRONG: Returns &mut Self (can re-call same method)
fn host(&mut self, h: &str) -> &mut Self { ... }

// CORRECT: Consume self, return new type
fn host(self, h: &str) -> Builder<HasHost> { ... }
```

### Builder — I Expose .build() Too Early

```rust
// WRONG: build() on all states
impl<S> Builder<S> { fn build(self) -> T { ... } }

// CORRECT: build() ONLY on final state
impl Builder<Complete> { fn build(self) -> T { ... } }
```

---

## Recipe: Typestate Builder (Copy-Paste)

```rust
use std::marker::PhantomData;

pub struct NoHost; pub struct HasHost;
pub struct NoPort; pub struct HasPort;

pub struct Builder<H, P> {
    host: Option<String>,
    port: Option<u16>,
    _state: PhantomData<(H, P)>,
}

impl Builder<NoHost, NoPort> {
    pub fn new() -> Self { Self { host: None, port: None, _state: PhantomData } }
}

impl<P> Builder<NoHost, P> {
    pub fn host(self, h: impl Into<String>) -> Builder<HasHost, P> {
        Builder { host: Some(h.into()), port: self.port, _state: PhantomData }
    }
}

impl<H> Builder<H, NoPort> {
    pub fn port(self, p: u16) -> Builder<H, HasPort> {
        Builder { host: self.host, port: Some(p), _state: PhantomData }
    }
}

impl Builder<HasHost, HasPort> {
    pub fn build(self) -> Config {
        // Invariant: typestate guarantees host/port are present.
        Config {
            host: self.host.expect("host set by typestate"),
            port: self.port.expect("port set by typestate"),
        }
    }
}
```

---

## Recipe: Enum FSM with Transitions

```rust
pub enum State {
    Idle,
    Running { progress: f32 },
    Done { result: Vec<u8> },
    Failed { error: Error },
}

impl State {
    pub fn start(self) -> Result<Self, Self> {
        match self {
            Self::Idle | Self::Failed { .. } => Ok(Self::Running { progress: 0.0 }),
            other => Err(other), // Invalid transition
        }
    }
}
```

---

## Advanced (Opt-In)

<details>
<summary>Compile-Time Transition Graph</summary>

```rust
trait CanTransitionTo<T> {}
impl CanTransitionTo<Running> for Idle {}
impl CanTransitionTo<Done> for Running {}

struct Machine<S>(PhantomData<S>);
impl<S> Machine<S> {
    fn transition<T>(self) -> Machine<T> where S: CanTransitionTo<T> {
        Machine(PhantomData)
    }
}
// Machine::<Idle>::new().transition::<Running>()  // Compiles
// Machine::<Idle>::new().transition::<Done>()     // Error: no impl
```
</details>

## Quick checklist
- Each enum variant holds only data valid for that state
- Typestate transitions consume `self` and return the next state type
- `.build()` exists only on the fully-initialized state
- Invalid transitions return errors or are unrepresentable
