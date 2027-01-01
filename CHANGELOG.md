# What's new

ubrain is pre-release: every version is a `.dev` version, and the API may still change between them. Each entry
says what you can do that you could not before, and how. Install a version by naming it:
`uv add "ubrain==0.51.0.dev1"` (or `pip install --pre ubrain`).


## 0.81.0.dev1 -- the motor cortex: a sequence of movements from memory (2027-01-01, not yet published)

The whole brain (`Brain()`) has a new region, `motor.cortex` (organ 33, preview). Inside a sequence of movements that
is rewarded at its end, it counts the movements made so far and joins that count to the present situation before the
rest of the brain reads it. So one unchanging signal ("go") can now be answered with several different movements in a
row, learned by reward like any other choice: nothing to attach, nothing to configure. Before this release the brain
could make a sequence only when each step had its own cue.

How it decides that it is inside a sequence: it follows every run of acts made in one unchanging situation with no
outcome between them, and says nothing at first. A run that ends with an outcome is evidence for counting in that
situation; a run that ends with a change of situation and no outcome (a delay, a cue shown twice) is evidence against.
The two are kept apart, and the count is spoken only where the first clearly outweighs the second. A sequence is
counted from about its fourth rewarded trial.

What we tested (24 fresh brains per arm, 600 trials, reward only at the end of a whole correct sequence, score = whole
sequences right over the last 100 trials; "muted" is `brain.mute("motor.cortex")`; the pass rules were written before
the run):

| task (4 possible movements) | region intact | region muted |
|---|---|---|
| one cued movement | 1.000 | 1.000 |
| three movements, a cue at each step | 1.000 | 1.000 |
| four movements with a repeat, a cue at each step | 0.868 | 0.868 |
| the same cue twice in a row, a cue at each step | 0.833 | 0.833 |
| three movements from one go signal | 0.917 | 0.019 |
| four movements with a repeat, from one go signal | 0.898 | 0.002 |

In every task without a sequence from memory the brain with the region equals the brain without it, life for life:
the cued tasks above, and ordinary tasks of one situation and one act per trial (0.815 and 0.815 with 16 situations,
0.991 and 0.991 with 4). The working-memory and night-replay tests of 0.80 give the same numbers as on 0.80.

What changes for you:

- Nothing, unless your world has runs of acts in one situation that end in an outcome. There the later acts of the run
  are learned as steps two, three and so on of that situation.
- An outcome (a value on the reward stream, whatever its size) ends a run; a world that reports no outcome on failed
  trials teaches the region only on its successes.
- At most 16 steps are told apart (`ranks` in the profile); a longer run stays at step 16.
- Taps: `motor.cortex.step` (the step number, 0 when no sequence is under way) and `motor.cortex.rank` (its code).
- A brain saved on 0.80 loads: the region is added at rest.

Limits, stated plainly: the region is a preview, with no law of its own measured yet; its evidence is the test above.
In each of the two from-memory tasks 2 of the 24 brains never learned the sequence (score 0.000; the others near
1.000); the cause is not yet known. A sequence whose every step is paid is not counted.


## 0.80.0.dev1 -- Wernicke's area reads: the next word from what was read (2026-12-31)

Give the brain text to read: `brain.attach("read", n=4096)` and then one word token a tick, `brain.tick({"read": 17})`
(an integer below n; token 0 ends a story; the tokens are fixed symbols you assign, no language model). Reading alone
builds Wernicke's area (organ 41) without Broca's. By day the words are kept; `brain.night()` writes them into count rows
(one row per context: the words that followed it) and gives every word its list of similar words, the words whose
followers are most like its own. After a night, at every word read, the area reports the probability it had given that
word before it arrived, as five taps (`brain.tap("language.wernicke.next_gated")` and the rest):

- `next_counts`: from exact counts and the current story's words;
- `next_gated`: the same, with the similar words speaking only for followers never read after the word before (the
  area's answer); `next_gated_sham`: its control, every word given another word's list;
- `next`, `next_sham`: an earlier design in which the similar words are mixed in everywhere (kept as its record).

What we tested on this release (the whole brain reading children's stories it had not seen, three readings each of
200 thousand, 1 million and 5 million words, 163 thousand test words; every rule written down before its run): on word
pairs the brain had never read, the similar words lower the cost of a word by 0.23, 0.30 and 0.36 nats against the
control at the three sizes; on pairs it had read they cost nothing (within 0.0005 nats of exact counts or better);
overall the gain is 0.027, 0.018 and 0.009 nats. So the similar words are for words in contexts never read, and that
share of text shrinks as the brain reads more (11% of words at 200 thousand, 2.5% at 5 million). The whole brain's
numbers equal the research model's at every word. Reading costs about 0.2 ms a word; reading 5 million words, the night
after them and 163 thousand test words took 18 minutes.

Nothing else changes: a brain without the `read` stream ticks exactly as in 0.79 (225 recorded tests identical; the
seven language tests differ only by the five new taps), and the whole-brain sweeps and the buffer, cortex, sequence
and stop batteries, re-run on this version, give 0.79's values.

What it is not: the count rows and the story's words are kept inside the area in this preview (exact memory; the
anatomy puts them in cortex and the hippocampus), Broca's area takes no part in reading, and a brain that reads does not
yet answer questions about what it read. PREVIEW.

## 0.79.0.dev1 -- Broca's word order damaged, and understanding a heard sentence (2026-12-30)

Ask how well a heard sentence fits what is seen: on a tick with a `scene` and a `heard` sentence, Broca's area reports
`fit` (read it as `brain._out["language.broca.fit"]`), the sum over the sentence's places of each heard word's row
against the look of the role its place carries, taken before the sentence is learned. To test a reversible sentence ("the
dog chases the cat" or the reverse), copy the brain and show the sentence with each scene; the higher fit is the brain's
reading. `Brain.lesion("language.broca:order", f)` damages Broca's word order instead of its cells: each place of the
sentence is lost with probability f, fixed once drawn and saved with the brain. A lost place gives no evidence to
understanding and, in speech, takes one of the roles the kept places leave free, at random, so one lost place costs
nothing. `Brain.lesion("<region>:<part>", f)` is the general form; a region refuses a part it does not have.

What we tested on this release (the whole brain, frozen eye trained on labels and no text, 32 new lives a width): speech
under the order lesion follows a formula from the undamaged brain's own rate, within 0.011 at ten points; the comprehension
of reversible sentences falls from 98-99% to chance along the undamaged reads of the places that survive, within 0.007 at
eight; naming is unchanged. Nothing else the brain does changed (seven earlier measurements of the whole rerun, every cell
identical). PREVIEW: the two areas are still islands.

## 0.78.0.dev1 -- Wernicke's and Broca's areas: a brain that learns words and their order (2026-12-30)

Attach a `scene` stream (`attach("scene", n=...)`: three looks, agent, action and patient, each a vector of n) and a
`heard` stream (three word tokens, integers >= 0) and the brain builds Wernicke's area (organ 41) and Broca's area
(organ 42). Show a scene and the sentence said about it on the same tick. Wernicke keeps one row per word, the mean of
the looks it was heard with; Broca counts which role fills each place in the sentence and fixes the word order once it
has held for 20 sentences. Show a scene without a sentence and the brain names it: attach a `said` stream and it says
three tokens in the order it learned. Nothing is trained and no language model enters: a word is a token, its meaning
what was seen when it was heard (the looks can come from any frozen eye). Both areas are islands: nothing else in the
brain reads them yet. `Brain.mute("language.wernicke")` removes the words, `Brain.mute("language.broca")` the order and
speech. A tick with no scene or no sentence is nothing heard or seen (both streams are events). On a tick with no scene,
`said` rests at zeros, which is also a sentence of token 0; read it on the ticks you showed a silent scene. Without the
two streams nothing changes.

Damage a region in part: `Brain.lesion("language.wernicke", 0.4)` removes 40% of the cells of every word's row,
`Brain.lesion("language.broca", 0.4)` 40% of the cells Broca reads a role's look through; `seed=` fixes which. The damage
is saved with the brain. A region that cannot be damaged in part refuses (use `Brain.mute` to remove it whole).

What we tested on this release, the whole brain with a frozen eye trained on labels and no text (32 lives a point): with
part of either area removed, naming and describing new scenes follow a law computed from the undamaged brain, within 0.02
at every point where at least a dozen cells are left; the word order (subject-verb-object, subject-object-verb or
verb-object-subject) is found from the scenes in 91% of lives by 40 sentences at 128 cells and in every life by 80, and in at
most 1 life of 32 when the scenes are shuffled against the sentences. PREVIEW: islands until a region reads them.


## 0.77.0.dev1 -- many things at once are not many pieces of evidence (2026-12-29)

For a brain that decides for many things in turn (an `entity` stream) and commits to a choice until the evidence is
enough (`hold` with `learning = "count"`). Outcomes that arrive in the same round, one per entity, often move together;
the brain counted them as independent and changed its mind on noise. It now measures how much a round's outcomes share
and counts only what is separate. With a reward that names every act's outcome, it also measures how the acts' outcomes
move together, such as one act's gain being the other's loss. Nothing to set: a round ends when an entity comes again. In
the test worlds (40 entities, neither act better) false changes of mind fell from 43-243 a run to 2-7, and a better act
was still found by every brain. Limits: one correlation stands for every pair of a round, and noise shared from one
round to the next is not measured. A brain with one entity, or none, decides exactly as before. A brain saved by an
older release loads, and its old certainty fades as new outcomes arrive (with `n_max` set; without a cap it stays).

One fault of 0.76 is fixed: with several entities in turn, working memory held the act of the entity before, not the
entity's own.


## 0.76.0.dev1 -- an act that has begun can be stopped (2026-12-28)

Attach a `stop` stream and the brain can cancel an act it has already begun. Attaching it builds the subthalamic nucleus and the
arkypallidal cells of the pallidum (organ 32). An act then takes 0.14 s to rise before it leaves, and a stop signal in time cancels
it. Give a tick near 0.01 s (`Brain(dt=0.01)`). A cancelled act earns neither credit nor blame; an act that leaves is credited to
the scene it was begun in. `Brain.mute("basal_ganglia.subthalamic")` and `Brain.mute("basal_ganglia.arkypallidal")` lesion the two parts.
Not supported yet: a stop stream together with an `entity` stream, which is refused. Without a `stop` stream nothing changes.

Measured in the whole brain, 168 new lives: failed stops go unpaid, so the value of going falls with the share of stops, and
the rate of failed stops follows from that value; both were predicted before the run and held. Three numbers are put in by hand: the
stopping time (95 ms, one recorded rat session), the rise, and the share of stops that never start.

Two faults of 0.75 are fixed. With a body tick, a reward was credited to the situation the brain was in when the act was
chosen, not when it was released. And a brain with a `taken` stream could not be saved.


## 0.75.0.dev1 -- which outcome arrived, and what it is worth now (2026-12-27)

A brain can now be told WHICH outcome arrived, not only how much: attach an `outcome` stream (`n` = the width of
your outcome codes) and give the code of what was consumed beside the reward. Attaching it builds the orbitofrontal
cortex (`orbitofrontal.ofc`, organ 21), which learns each act's outcome in each situation. A `devaluation` stream
tells the hypothalamus what each outcome is worth now (a code `sum_k (1 - w_k) o_k`, held until set again), and the
striatum's Go race prices each act by the current value of the outcome it predicts (the part `dms`, organ 51;
`Brain.mute("basal_ganglia.striatum:dms")` lesions it). With nothing devalued the brain acts exactly as without the
streams (a permanent test). Without an `outcome` stream nothing changes.

A body can now say which act it actually performed: attach a `taken` stream (no `n`; its acts are the action
stream's) and give, on the tick after an act and beside its reward, the index of the act done -- a forced trial with
one lever out, an order filled differently, a teacher's hand. Every learner (memory, the striatum, the forward model,
the working memory's act, the orbitofrontal cortex) and the arbiter's credit then take the reported act, through a
new stateless region `motor.efference`, built only with the stream. None, or the brain's own act, leaves the brain
exactly as without the stream (a permanent test). The class was named since N.3 and refused as not built.

Measured in the whole brain: forced training, devaluation and an unrewarded free-choice test, 36 settings at
100 lives each. Memory never proposes the devalued act, the price follows its formula, muting the orbitofrontal
cortex returns the choice to chance, and with nothing devalued the brain acts as without the organ, act for act.
Known limit: with free-choice training the effect is smaller (memory commits each situation to the first act that
paid); a body that can offer one act at a time and report it through `taken` gives the full effect.


## 0.74.0.dev2 -- a saved brain from 0.73 loads (2026-12-16)

0.74.0.dev1 refused some brains saved by 0.73: a brain carried from 0.72 into 0.73 took the striatum's `context`
from the release and never stored `context_weight`, so its next save lacked it, and 0.74.0.dev1's shape check
rejected the file. A retunable setting a file never held now takes the release's value on load, as an added one
does; what the brain learned is kept exactly. If 0.74.0.dev1 started a fresh brain in place of yours, your saved
file is untouched only if nothing saved over it: load it again on 0.74.0.dev2.


## 0.74.0.dev1 -- the brain remembers what it did (2026-12-16)

The working memory now holds the brain's own acts. Each entity's buffer keeps, for every situation, the act the brain
last took there (the efference copy of the chosen act, a tick late), and the striatum reads it with the held history.
On delayed alternation (the act that pays is the one NOT taken last time at the same choice point) the whole brain
was at chance on 0.73; it now learns it.

- `prefrontal.buffer`: `act_memory = true`, a new `act` input (`control.handover.choice`) and a `context` output: the
  held history plus the act last taken in the present situation, bound to its own role.
- `basal_ganglia.striatum`: a new `recent` input, read as features ADDED to the plain ones (their sum, at unit length),
  not in their place. The plain features (`context` = the held history, as in 0.73) carry what was learned before an
  act was remembered in a situation; the added ones carry the act's own contingency. Feeding the act memory through
  `context` alone (the first pilot) changed a situation's features the moment an act was remembered there, so a value
  learned once no longer applied and a moved rule had to be learned again per remembered act: reversal fell from 0.95
  to 0.70. Added features keep reversal at 0.95 and the one-trial milestone at its 0.73 level, with alternation learned.
- Living brains migrate: the buffer is born anew (working memory is transient); what the striatum learned is kept.
- Measured on the whole brain (40 lives): delayed alternation 0.65 / 0.59 at delays 2 / 16 with the buffer, 0.41 /
  0.34 muted; delayed match +0.11 / +0.10 over muted; reversal 0.95; one-trial 0.77 on 80 lives (0.81 without the
  act memory, a difference of one or two lives in 47).


## 0.73.0.dev1 -- the working memory reaches the act (2026-12-16)

The whole brain now holds what it saw and uses it when it chooses. Before, the prefrontal buffer wrote every tick but
nothing read it at the choice, so muting it changed no act. On delayed match-to-sample (a sample, a delay, then a
choice that depends on the sample) the whole brain scored at chance with or without it; after 200 learning trials
it now scores 0.62 at a 2-tick delay and 0.61 at 16, against 0.50 with the buffer muted, and 0.81 after 600.

- The buffer writes when its item CHANGES (repetition suppression) and decays per write (`clock = "ring"`,
  `gate_by = "change"`); its new `held` port carries the last `held_m` items bound to recency roles.
- `held` is LATCHED: it emits what was held at the end of the last tick, whatever the step order, and the timing
  table declares its wires one tick late.
- The striatum reads it as `context`, SUPERPOSED on the present code at equal energy (`context = "sum"`,
  `context_weight`); the supervisor's switch stays bound. Episodic control stays keyed on the present: with the
  history in its key, stale one-shot episodes ruled after a change (the organ check's reward just after a reversal
  fell from 0.88 to 0.14); with the history on the striatum alone it is 0.90. Binding the history instead made every
  past make the present look new: 16 interleaved entities on a history-free task fell from 0.99 to 0.77.
- **The hand-over arbitrates by reliability** (`arbitrate = "reliability"` in the whole profile): each situation keeps
  a running outcome for the memory and the habit controller, and where they propose different acts the more
  reliable one acts; memory keeps new situations and ties. Before, episodic control acted whenever it proposed,
  so on a delayed choice it chose blind to the past (FB-0267).
- **Order independence is tested**: every step order the declared timing allows gives bit-identical results.
- With an `entity` stream each entity holds its own history (FB-0266).
- Living brains migrate: a brain saved on 0.72 loads with the buffer born anew at the new settings (working memory
  is `transient`) and the striatum's `context` retuned (`retunable`); what they learned is
  kept, and the lineage records both (`added`, `retuned`).


## 0.72.0.dev1 -- organs as classes, circuits as templates (2026-12-15)

Every brain behaves exactly as on 0.71: the whole test suite reproduces a recorded run of 0.71 tick for tick, and
saved brains load and continue unchanged.

- **Every organ is a class** in its own module under `ubrain.organs` (an `Organ`: its ports, the laws that
  certify it, `make`, `step`, `reset`). `ubrain.regions` keeps the registry and every old name.
- **Saved brains name their parts by stable ids**, not by the file their code lives in, so code can move
  without breaking a saved brain.
- **Each wire's timing is declared** (`ubrain.timing`): same tick or next tick.
- **`Brain.tick_many(events)`** runs many events in one call, exactly as ticking them one by one.
- **The night finds its organs by role, one night per circuit.** Organs declare their part in the night; a brain
  with two long-term stores runs a night in each, and `recall_episode(..., circuit=)` names the one to read.
- **Circuits (preview).** A wiring can define a circuit once and place tagged copies of it (`"@left"`,
  `"@right"`); they compile to ordinary instances (`kind@tag`). `Brain.mute("@right")` lesions a whole circuit.
  A brain built from a bare wiring still draws every region from one generator; pass `_generators` (one per
  instance) when you compare lesions, as `Brain()` already does.

## 0.71.0.dev1 -- temperament at birth, and the whole brain's outcome for every action (2026-12-13)

- **Set a brain's temperament.** `Brain(temperament={"basal_ganglia.striatum.hold": True,
  "basal_ganglia.striatum.z": 1.0, "basal_ganglia.striatum.cost": 0.05})` gives the default anatomy a committed
  choice without writing a wiring. Only the listed knobs are accepted, each in its range; the temperament is kept
  in the saved state. A brain built from an explicit wiring sets these in the wiring instead.
- **A reward may carry one outcome per action on any brain.** Send a list with one value in [0, 1] for every
  action; the striatum learns every entry, episodic control the entry of the act it took. A scalar reward works as
  before.
- **A held act is the whole brain's act (preview).** When the striatum holds its act for an entity, the hand-over
  releases that act even if episodic memory proposes another; memory still chooses an entity's first act. A brain
  without a hold is unchanged.
- **Evidence on a situation code (preview).** `learning = "count"` now works when the striatum reads a code: each
  action's value is fitted by recursive least squares, so its standard error at a situation shrinks with the
  evidence along that situation's direction. `prior` sets the starting information; `n_max` caps the memory by
  forgetting only along directions that new outcomes reach. On one-hot codes it is the table's count law.
- **The datasheet states the hold** (FB-0018, FB-0019, FB-0041): the switch rule, the standard error it uses, and what bounds the switches on equal values (a logarithmic count, a constant rate, or the alpha bound).
- **Spend the switch threshold (preview).** `alpha` (with `hold = true`) raises the threshold at an entity's n-th
  decision to the normal quantile of alpha / n. When situations change between decisions, a fixed `z` keeps
  switching at a steady rate however much evidence there is; with `alpha` the expected number of needless switches
  over a run stays below alpha times the log of its length, while a real advantage is still taken up. The
  temperament accepts `learning`, `n_max` and `alpha`.


## 0.70.0.dev1 -- a committed choice, and an outcome for every action (2026-12-12)

- **Hold the act you chose.** `player` and every profile with a striatum take `hold = true`: for each entity
  the striatum keeps the act it last took unless another act's value beats it by `cost` plus `z` standard errors of
  the difference. Without it the striatum may switch on every tick when its values are close, and a body that pays to
  switch (a trade, a gait change) pays every time.
- **How sure the values are.** `learning = "count"` (table striatum) learns each value as a sample mean, capped at
  `n_max` outcomes, so its standard error shrinks with evidence; the default rule keeps its constant rate. The new
  output port `uncertainty` gives the standard error per action.
- **An outcome for every action.** A reward may be a vector with one entry per action: each value learns from its own
  entry (a body that can see what every act would have paid, as a market can). A wrong width is refused.
- Nothing changes for a brain that sets none of these: its state and its acts are as before.

## 0.69.0.dev1 -- one brain deciding for many entities (2026-12-12)

**A whole brain now serves many entities in turn** (symbols, units, objects, speakers): `attach("entity", n=...)`
names, on each tick, the entity that tick decides for, and the reward on that tick is the outcome of THAT entity's
last act. Until 0.68 a reward always credited the previous tick's act, so one brain interleaving 16 entities learned
at chance (0.49); with the stream it learns as one brain per entity would (1.00 on the same world; FB-0256, FB-0018).

- Every pending credit is kept per entity: the striatum's tags and its decision awaiting the act taken, episodic
  control's fading trace, gate and predicted votes. What is learned (the values, the store) stays shared, so what one
  entity teaches reaches the others through the code.
- The act released on a tick reaches its learners on the next tick, which is another entity's: each arriving act is
  kept for the entity it was released for.
- With one entity, or no `entity` stream, the brain acts exactly as before (tested); a brain with no stream saves
  and loads as before. The per-entity maps are exact memory, listed in `structures.py` with their neural replacement.
- Not yet: the act taken from outside (`taken`, N.3b), full-information rewards, the committed choice.


## 0.68.0.dev1 -- describe() says what a sense takes; the four books (2026-12-12)

- **The README now introduces the four books of the Untrained Brain Series** (section *The books*): Volume 1
  *Brain Architecture* (the theory, on Leanpub), Volume 2 *The Design of ubrain*, Volume 3 the programming guide and
  Volume 4 the textbook, each linked as it is released.

- **`describe()["classes"]["sense"]["type"]` now names what `attach("sense", ..., codec=...)` accepts**: a frozen
  codec (a model with `encode(items)`), bare or fitted as a `Sense`; the brain maps a bare codec's codes onto its own
  inside. Until 0.67 the row still said a fitted codec only ("raw codes: not in this release"), though 0.67 attached
  a bare codec. Nothing a brain does changes: only the description (FB-0240).


## 0.67.0.dev1 -- a brain acts in a world of one situation (2026-12-10)

**A whole brain now acts, tick after tick, on one repeated, unchanging situation, whichever way its sense was
attached.** Until 0.66, `Brain().attach("sense", codec=...)` with a bare codec lost the sense's code from the second
tick of a one-situation world (a bandit, an operant chamber with one lever): the sense's set-point became that
situation, the situation's deviation from it was nothing, and the brain saw a zero code (no act on most ticks). A
`Sense` fitted on one item had the same fault (its code was 0/0).

- **An input at the set-point is coded as the set-point's own direction.** A code is the input's deviation from the
  sense's set-point, set to unit length; an input within the floor of the set-point (its deviation no longer than a
  tenth of its own length, the floor the critical period already uses for news) has no direction of its own, and the
  brain now gives it the set-point's (`ubrain.codecs.centred`). The first view of a thing passes raw, as before, and
  every later view of the only thing in the world is coded the same.
- **What else moves.** Every input farther than the floor is coded bit for bit as in 0.66. In a varied world the only
  change is where the first thing repeats before a second thing has arrived (a tick or two at a life's start); those
  ticks now carry a code where 0.66 had none, so a life's later ticks differ from 0.66's in value but not in law: the
  organ checks and milestones were re-run on this version and pass as before. Recognition (habituation) of the
  repeated thing keeps working: it is the same entry of the brain's record at every view.
- **Brain after brain in one process keeps memory flat.** The fixed random matrices a brain rebuilds from its seeds
  (the dentate's projection, the cortex's expansion) were cached for the process without limit, about 32 MB for
  every new brain (30-37 GB a process over 2000 brains). The cache now keeps the 16 most recently used; a matrix
  rebuilt after eviction is the same bit for bit, so no brain acts differently.
- This version also carries the time base (`Brain(dt=...)`), acting as a rate, memory in real time and the default
  chamber, all bit-identical at the default tick (their own notes in the source history).


## 0.66.0.dev1 -- the whole brain's main path through the cortex (2026-12-02)

**The whole brain `Brain()` acts exactly as in 0.65, tick for tick.** What changed is where things sit, so that later
releases can give organs their contents without rewiring the brain:

- **The present now reaches every reader through the cortex.** Two new regions, `cortex.sensory` and
  `cortex.association`, sit between the thalamic relay and everything that reads the present situation (the
  striatum, episodic memory, the prefrontal buffer, the supervisor, the cerebellum's forward model). For now each
  passes its input on unchanged; their learning comes with the senses' upbringing.
- **The outcome passes through the hypothalamus.** `hypothalamus.drives` hands the world's reward to the striatum and
  to memory unchanged. When a body gives the brain an inner state (hunger, thirst), this is where the reward is
  computed from it.
- **The motor end has three gates:** `stop`, `freeze` and `asleep` on `motor.spontaneous`. While one is set, no act is
  released, neither the chosen one nor a spontaneous one. Nothing is wired to them yet.
- A brain saved by 0.65 or earlier takes the three stages on load (`brain.lineage[-1]["added"]` names them); what it
  learned is kept.


## 0.65.0.dev1 -- memory learns from an outcome that comes after several steps (2026-12-02)

**The whole brain's episodic memory now learns when the outcome arrives some ticks after the act.** Until 0.64 its
item store wrote a memory only when exactly one decision preceded the outcome, so in any world where the act is
followed by waiting, a delay or other steps before the reward, memory never wrote and never acted.

- **Every recent step is credited, the nearest most.** When an outcome arrives, each of the latest decisions still
  within the window gets its own memory, weighted `elig_lambda ** age` (age 0 the last decision before the outcome),
  while that weight is at least `elig_eps`. The defaults, `elig_lambda = 0.5` and `elig_eps = 0.05`, credit the last
  five decisions. Both are parameters of `hippocampus.episodic_control` in a profile.
- **Crediting only the last step would have been wrong.** If the decisive act is followed by a neutral step (a wait, a
  fixation), the last step alone would get the credit and the decisive act none: a superstition on the waiting step.
  The window credits the act wherever it lies inside it. The law was measured in the research engine against that
  rule, against writing nothing and against writing the whole episode as one memory (which merges different episodes
  once they share most of their steps).
- **One limit is known:** a later outcome of the opposite sign rewrites a memory of the same step whatever their
  weights, so a weak, distant credit can erase a strong, recent one. It is open.
- **Where one decision precedes the outcome nothing changes,** bit for bit. A brain saved by 0.64 or earlier loads
  with the defaults.
- `ubrain.hubs`: every input of the striatum declares the rule it enters under (what it chooses, times, teaches,
  modulates or gates), held by tests; it changes no behaviour.


## 0.64.0.dev1 -- the whole brain has working memory and the cerebellum's prediction again (2026-12-02)

**The whole brain `Brain()` now holds the prefrontal buffer and the cerebellum's forward model** (0.63's
`whole_history`). It acts faster on the structured stretches of a repeating sequence than on random ones, as people do
in the serial reaction time task, and it keeps the long-term memory the whole's checks require.

- **A prediction times the act; it does not choose it.** With `basal_ganglia.striatum.predicted` wired, the striatum's
  choice is the plain Go race on the evidence, `a ~ q / sum q`, exactly the draw an unwired striatum makes, and the
  act's time is `(theta - log p_a) / sum q`, where `p_a` is the start level the prediction set for that act. The
  expected act comes out fast, the unexpected one slow, and no act is chosen because it was expected. In 0.63 the
  prediction also moved the choice, and where the next situation was not predictable that cost the cortex's remote
  memory; that is gone. The part is `ubrain.promoted.prept.timed`, released from the research engine with its laws
  measured there.
- **`whole_history` is now an alias of `whole`** (the same anatomy under its old name).
- **A brain saved under 0.63 or earlier takes the two organs on load.** They are born at their profile's settings,
  everything it learned is kept, and `brain.lineage[-1]["added"]` names them. The observables `surprise` and `held`
  are carried again; `novel` (the salience gate) is still not in the whole.


## 0.63.0.dev1 -- a saved brain takes new organs on load; a loaded brain never shares a sense (2026-12-01)

**The whole brain `Brain()` is unchanged: it acts exactly as in 0.62.** A profile with working memory
(`prefrontal.buffer`) and the cerebellum's forward model (`cerebellum.forward`) ships as `whole_history`. That brain
acts faster on the structured stretches of a repeating sequence than on random ones, as people do in the serial
reaction time task, including sequences where only the last two items tell what comes next. It is not served as the
whole yet: where the next situation cannot be predicted, its prepared acts cost the long-term memory that the whole's
checks require. It will be served once that is repaired.

- **The act's time.** In `whole_history`, `control.handover` reports `rt`, the act's reaction time, for whichever
  region acted. Memory's acts are timed on the same prepared start levels as habit's.
- **A saved whole brain takes this release's anatomy both ways when you load it.** Since 0.58, regions a release no
  longer builds are dropped. Now the regions a release adds are born on load, at their profile's settings. Every
  kept region continues exactly as it was saved, the wires are this release's, and the lineage lists what was added
  (`brain.lineage[-1]["added"]`). One file always grows the same new regions. So a brain saved now will take the
  organs later releases add, everything it learned intact.
- **`Brain.load(path, codecs={...: other_brain.codecs[...]})` no longer shares the other brain's sense.** Given a
  living brain's sense, the load takes only its frozen codec and rebuilds the sense's learned set-point from the
  file, so the original living on can never move the loaded brain's codes.


## 0.62.0.dev1 -- the working-memory buffer can write every item; the prepared race is exact when it has nothing to prepare (2026-11-30)

Nothing changes in the whole brain `Brain()`: neither part below is in its anatomy yet. They are the first steps to
bringing working memory and the cerebellum's prediction back into it.

- **`prefrontal.buffer` has a `write_floor`.** A write's strength is `write_floor + (1 - write_floor) * gate`, so `0`
  (the default) is the buffer as before: only what the novelty gate passes is written. `1` writes every item alike.
  Its law was measured in the research engine on this buffer: what it holds is predicted within a hundredth, down to
  small codes. On the per-tick clock with a write floor, the buffer now refuses too few slots, where a reused slot's
  old item would outweigh the new one.
- **The striatum's prepared race with no prediction is now the plain race exactly.** Before, wiring `predicted`
  changed every choice's random draws even when there was nothing to prepare. Now a brain with the input wired but
  no prediction acts exactly as one without it, and the reaction time it reports there is drawn from the race's
  own law without touching the choices' random stream. A buffer saved before 0.62 loads as the gated buffer it was.


## 0.61.0.dev1 -- lesion one part of a region (2026-11-30)

**You can now silence one part of a region, not only the whole region.** `Brain.mute("<region>:<part>")` works like
muting a region: the part still runs and learns, and what it contributes reads as absent. `on=False` restores it,
and a saved brain keeps its lesions. A region lists the parts it allows in `RegionSpec.parts`. The hippocampus has two:

- `hippocampus.episodic_control:items` -- the episode store's daytime vote (the brain's memory of single episodes);
- `hippocampus.episodic_control:replay` -- the night's replay of those episodes into the cortex.

```python
b.mute("hippocampus.episodic_control:replay")   # sleep still passes, but nothing is copied into the cortex
```

Nothing changes for a brain with no part muted.


## 0.60.0.dev1 -- the rewrite of a contradicted memory, measured (2026-11-30)

**No change in behaviour; the rule behind 0.59's rewrite now has a measured law.** When the same episode ends
differently, the hippocampus replaces the old entry (0.59). That rule is now one shared part, used by the whole brain
and by the research engine, and its consequences were predicted and then measured after every rule of a world
changed:

- **The intact brain follows a recently learned rule's change within a night.** Without the rewrite it took two and a
  half to four weeks wherever it had made errors before the change: those failed entries stayed and voted against
  the new choice.
- **A long-held rule is harder to drop.** A rule held for 150 nights keeps the brain on the old choice for about a week
  even with the rewrite, because the cortex has learned it.
- **The cortex alone (no hippocampus) keeps an old rule three to four weeks.** Without the rewrite it keeps it longer
  than the five weeks tested.

Everything you saved with 0.59 loads unchanged: the state format did not change.


## 0.59.0.dev1 -- memory that lasts: two stores and a night that consolidates (2026-11-29)

**The whole brain now remembers rare things for weeks.** Before, a situation met a few times was forgotten by the next
night, because the night summed every decision into one store and frequent situations buried rare ones. Memory now
has two stores, as in the brain:

- **The hippocampus keeps each episode as its own entry**, readable for about two months (natural forgetting, one in
  56 entries a night). Repeating an episode refreshes it.
- **Each night its rewarded episodes are replayed into the cortex**, whose long-term store is now a large sparse code
  (16 times the key's width, 5% active) learned by plain Hebbian writes and scaled down slowly each night. No
  error signal is needed: the expansion keeps rare and frequent memories from crowding each other.
- **A contradicted memory is rewritten**: when the same episode ends differently, the old entry is replaced, so
  the night no longer replays a rule the world has dropped.
- **Memory defers when it knows only bad options**: if every act it remembers for a situation failed, the habit
  system and exploration act instead of the least bad.

Measured on the whole brain against 0.58 (100 lives): rare situations recalled 1 to 12 nights later at 0.55-0.64
against 0.30-0.35 (chance 0.25); reward just after the rules change 0.85 against 0.73; frequent situations and a
stable world unchanged. After a hippocampal lesion the cortex alone still answers, more so the older the memory
(remote memory is the cortex's, as in retrograde amnesia).

- **Saved brains load.** A whole brain saved by 0.58 or earlier takes the two stores on load: its hippocampal entries
  start empty (episodes from here on) and its old long-term vector, which cannot become the new store's synapses, is
  dropped at the first night. Everything else it learned is kept.
- **New parameters** of `hippocampus.episodic_control` (the whole brain sets them): `items`, `E`, `f`, `night_eta`,
  `night_rho`, `night_h`, `night_sigma`, `g_h`, `beta`; of `cortex.store`: `gamma_L` (its per-tick decay; the whole
  sets 1.0, the decay happening at night). With `items` off, memory is exactly as before.
- **The amygdala stays in the brain; its test waits for a body.** With two stores, the amygdala no longer changes
  which act is chosen in the 0.58 test, where "important" was a number attached to a situation. It made no
  difference at delays of up to 28 nights either. Emotion belongs to a brain with a body: the amygdala's next test is
  fear learning and its extinction on body signals (pain, food, a push), once the brain has them. Until then it is
  installed (it still strengthens the memory of intense outcomes) but not certified.


## 0.58.0.dev1 -- the whole brain rebuilt from the ground, and an amygdala (2026-11-28)

**The whole brain now holds only organs that pass every test in the whole.** Each organ was tested by its own
published paradigm, with the organ muted against intact. Seven organs of 0.57 kept their own laws but never reached an
act: the salience gate, the prefrontal buffer, the forward model, the mode controller, the episode store,
acetylcholine and the hippocampal replay trace. They are taken out of `Brain()`, together with the senses' binding,
which nothing read. Each comes back one at a time, once something that chooses reads it and its paradigm shows the
difference.

- **Nothing you see changes.** The rebuilt brain acts exactly as the 0.57 brain did, act for act. This was checked
  on two sizes and three seeds, with nights and reversals, with and without the amygdala.
- **What is in it:** the thalamic relay, memory that acts (episodic control) and its hand-over, the striatum's values
  and Go race, noradrenaline and the supervisor that ejects a context, the motor end, and the cortex's long-term
  store that the night fills.
- **Saved brains load onto the new anatomy.** A whole brain saved by 0.57 or earlier loads with the dropped regions
  removed. Everything the rest learned is kept exactly. `brain.lineage[-1]["stripped"]` names what was dropped. Its
  random choices from then on are new draws, so its acts are statistically the same, not identical.
- **Retired with their organs.** Attaching any of these is refused with the reason:
  - the `state` stream (it was the mode controller's);
  - the `acetylcholine` modulator.

  Also removed:
  - the `memory`, `mode` and `recollection` outputs;
  - the cue ports that recalled the episode, the buffer and the cortex.
- **Observables:** `describe()["observables"][k]["carried"]` says whether this brain carries an observable. `novel`,
  `surprise` and `held` are not carried in 0.58, so `read` gives their absent value.
- **Sleep pressure** now measures episodic control's day: the outcomes it has stored since the last night, over its
  own horizon. A night empties it into the long-term store, as before. No night is forced.
- **Each region of the whole brain draws from its own random generator,** keyed by the brain's birth and the region's
  name. It covers both the region's structure at birth and its choices. A region is the same whatever else the anatomy
  holds, and muting one changes only what that region does. Before, one shared generator made a lesion move the acts
  of regions it never touched. Circuits built from a profile keep one generator, as before.
- **The 0.57 anatomy is kept as the `route` profile,** for research: `Brain(profile("route"), manifest)`.

**An amygdala: what matters is remembered longer.**

- **To use it:** call `brain.attach("modulator", "intensity")`, then pass `"modulator.intensity": x` (0 to 1) with
  each reward. It says how intense the outcome was: a shock or a feast is 1, an ordinary outcome near 0.
- **What it does:** the amygdala learns how intense each situation's outcomes are. It strengthens the memory the
  brain acts on, as that memory is written, in proportion. Important situations' choices are kept longer; neutral ones
  are crowded out a little, as in people.
- **Measured in the research engine and on the whole brain:**
  - With the amygdala muted, important situations' later accuracy falls, by 0.046 at 100 trials of delay in the
    whole brain (about 4 standard errors).
  - Neutral situations pay a little at short delays.
  - All four of its laws held in the research engine.
- **Without the stream there is no amygdala.**

## 0.57.0.dev1 -- the striatum can prepare its next act from a prediction (2026-11-28)

- **New input `basal_ganglia.striatum.predicted`, off by default.** Wire it to a prediction of the present situation
  (in the whole brain, `cerebellum.forward.prediction`) and the striatum's Go race gets start levels: an act the
  brain values on the predicted situation starts nearer its threshold. It wins more often and is released sooner. With
  no prediction, or nothing valued on it, the race is the Go race as before. It needs a situation code and
  `release = "race"`, and it raises an error otherwise.
- **New output `basal_ganglia.striatum.rt`: the race's reaction time** when `predicted` is wired (in the race's own
  time units), `None` otherwise. A task can now reward speed.
- **`ubrain.regions.prepared(striatum, prediction)`** gives the start levels the striatum would use.
- **Nothing changes unless you wire it.** `Brain()` does not wire it yet. In the whole brain on a random world the
  forward model's prediction is noise, and the striatum would read it as a confident one. Switching it on waits for a
  measure of how much a prediction should count.
- The race rule is promoted unchanged from the research engine, certified there by its seven laws of the prepared
  race.


## 0.56.0.dev1 -- a brain can grow a new sense while it lives (2026-11-28)

- **`brain.attach("sense", ...)` now works on a living brain.** Every whole brain is built with all the sense routes
  its size allows (4 for `small`, 8 for `standard` and `large`), the unused ones closed. A sense attached later takes
  the next free route: nothing is rebuilt, and nothing the brain has learned is lost. The new sense starts its own
  early period then, as a newborn's would.
- **While the new sense is silent, the brain perceives exactly what it did before,** and keeps everything it learned
  (its later spontaneous acts differ, since the new sense took one draw from its generator). When the new sense speaks,
  it is part of what the brain perceives, and the brain's old memories are cued a little less sharply while it does:
  a familiar situation's code then matches the old one at about 0.71 if the brain had one sense before, about 0.81
  with two, about 0.84 with three.
- **One way of combining senses, whatever their number.** What the brain perceives is the sum of the senses that are
  speaking this tick. Each sense's own mapping onto the brain's sphere keeps the senses apart.
- **Fixed: a brain with several senses of its own fed its memories an out-of-date list of known things** while those
  senses were still settling, and after a save and load it could continue slightly differently. Both are fixed.
- **Saved whole brains from 0.55 or earlier cannot continue under 0.56** (their perception was formed another way).
  Loading one raises an error that says so; start a fresh `Brain()` with the same identity
  (`Brain(identity=...)`) and regrow it from your own record of its life. Circuits built from a profile load as before.


## 0.55.0.dev1 -- memory acts whenever it is sure, in any mode (2026-11-27)

- **Memory is no longer barred when the brain is in its default mode.** Since 0.33 the whole brain's episodic memory
  acted only on executive ticks. On the other ticks, about one in fourteen in a task where something is always asked,
  habit decided instead, and habit is a little less reliable than a sure memory. Now memory acts whenever its votes
  clear the hand-over's criterion, whatever the mode. The brain earns slightly more in every phase of the organ check:
  1.000 / 0.870 / 1.000 (while the rules hold / just after they change / later), against 0.996 / 0.866 / 0.997.
- **What it changes in the organ report:** the forward model and the mode controller no longer cost reward when
  active ("no change" instead of "miscalibrated"). The salience gate, whose benefit came only through that bar, also
  reads "no change". None of the three has a job that pays in that task yet. The modes still decide when the brain
  consolidates and plans.
- **Saved brains:** a whole brain saved by 0.54 or earlier has the bar lifted when it loads. Its state is unchanged;
  from then on memory acts whenever it is sure.


## 0.54.0.dev1 -- an unchanging world no longer blinds a sense for life (2026-11-27)

- **A sense's early period now ends on experience, not on time.** Each sense spends its first inputs learning what
  its world looks like on average, then holds that. Until this version the period ended after a fixed number of
  inputs. A brain shown one unchanging picture through the whole period therefore took that picture as its world's
  average, and could never see it again: the picture coded to nothing, for life. The other things it then met also
  lost much of their distinctness, so its memory of episodes held markedly less.
- **Now an input that repeats what the sense already knows does not count toward the period.** The period ends only
  after enough inputs that differ, as an animal reared in the dark keeps its critical period open. After a whole
  period of one picture, the brain now recognises that picture far more often than before, and its memory of
  episodes holds more, both by the amounts the law predicted before the measurement.
- **Nothing changes in a world that varies:** there every input counts, and a sense behaves exactly as in 0.53, step
  for step.
- **Saved brains get the repair where it changes nothing they lived:** a brain saved by 0.53 or earlier whose sense
  is still in its early period, and whose every input so far differed from the last, takes the new behaviour from its
  next input, holding exactly what it held. That is where the two behaviours agree, so nothing it already saw is coded
  differently. A sense whose period is over, or that has already counted a repeat, keeps the behaviour it lived with
  and continues exactly.


## 0.53.0.dev1 -- a brain knows who it is (2026-11-27)

- **Every brain is an individual.** A fresh `Brain()` is born with its own id and birth time. A saved state records
  the individual it belongs to, so `brain.save(path)` and `Brain.load(path)` carry the same individual on. Two brains
  with the same seed and the same experience are still two individuals: `brain.identity` tells them apart.
- **A copy is a new individual, with its parent recorded.** `Brain.load(path, fork=True, name="twin")` starts a new
  individual from a saved state. Its identity names the parent, the saved state's content digest and its tick count.
  At the moment of forking, the fork's content is exactly its parent's.
- **Name one born elsewhere:** `Brain(identity={"id": ..., "born": ...})`, for an application whose own record of the
  birth is older than its brain's state.
- **One running copy per individual:** `ubrain.identity.Claim(directory)`. `claim(brain)` refuses a second live process
  running the same individual. It also refuses an older state going on as the same individual: that is a fork, or the
  owner's explicit rollback, `claim(brain, rollback=True)`, which is recorded. Call `record(brain)` after each save and
  `release(brain)` at exit.
- **The state file is schema 3.** A file saved by 0.52 or earlier loads and continues exactly as before. It is given
  an id that is the same every time that file is loaded, with its birth unknown and no parent.


## 0.52.0.dev1 -- the brain acts even when nothing around it changes (2026-11-27)

- **It no longer goes still in a world that stands still.** A sense adapts to what never changes, as an eye does to an
  image held perfectly still, so a brain shown one unchanging picture saw nothing, and before this version it then did
  nothing at all, ever, even where one act of its own would have changed the picture. Now, when no part of the brain
  chooses, it makes a spontaneous act now and then, as a baby kicks before any kick has paid. That is how it finds
  the act that works and starts learning. On the classic infant task (an act that makes a mobile move) every brain now
  learns it, against fewer than half before.
- **Nothing changes where the brain already chooses:** a spontaneous act comes only when no part chose, so in a
  world that keeps giving it something to see, the brain does exactly what it did in 0.51.
- **You can see it:** the whole brain has a new part, `motor.spontaneous`; `ubrain.observe.observe(brain)` shows its
  rate and how many acts it has made on its own. A brain saved by 0.51 loads and continues exactly as it was, without
  it.


## 0.51.0.dev1 -- the brain notices when its world has changed (2026-11-27)

- **It switches context when its expectations keep failing.** When actions it expected to pay stop paying, often
  enough to be more than bad luck, the brain treats the world as changed. It starts a fresh context for its habits
  and clears the long-term memory the old world wrote, so it learns the new rules instead of slowly unlearning the
  old ones. Just after a change it now earns markedly more on the same task (0.86 against 0.68 before). Nothing to
  call: it happens in `brain.tick()`.
- **You can see it:** the whole brain has a new part, `prefrontal.supervisor`; `ubrain.observe.observe(brain)` shows
  how often it has switched, and `ubrain.debug.trace` tests it with the other parts when it explains a
  choice.
- **Every new brain has it, whatever its size.** A brain saved by 0.50 loads and continues exactly as it was, without
  the supervisor: a saved brain keeps the anatomy it was saved with.


## 0.50.0.dev2 -- the README and this page, rewritten for users (2026-11-26)

- **Documentation only;** the brain is the same as 0.50.0.dev1. The README now shows how to use ubrain: install, a
  brain that learns in ten lines, sleep, saving and loading, asking it, looking inside, senses and bodies, and other
  AI under its control. This page says what each version lets you do.


## 0.50.0.dev1 -- long-term memory that decides, and knows when to let go (2026-11-26)

- **Memory now lasts past the night and reaches decisions.** Each night the brain moves what it learned about its
  actions (which choice paid where) into a long-term store; by day it decides from both. In a world that holds still
  it chooses better than before; nothing to call -- it happens in `brain.night()`.
- **It lets go when the world changes.** When the long-term memory's predictions start failing more often than the
  day's, the brain forgets it faster, so old habits do not hold it back after a change.
- **Brains saved by 0.49 load and continue:** their long-term store starts empty.


## 0.49.0.dev2 -- a fix for the debugger (2026-11-26)

- `ubrain.debug.trace` no longer changes the brain it inspects (it could, on a whole brain with a learning sense).
  Upgrade if you use the debugger.


## 0.49.0.dev1 -- see inside a running brain (2026-11-26)

- **`ubrain.debug`**, read-only on the brain it looks at:
  - `FlightRecorder(brain, n=256)` keeps the last ticks (senses, every output, the actions); call
    `rec.capture(senses, actions)` after each tick and `rec.dump(path)` when something goes wrong;
  - `trace(brain, senses)` tells which parts made a decision (each muted in turn on a copy);
  - `first_divergence(a, b)` finds where two brains first differ (two versions, or before and after a change);
  - `check(brain)` lists problems in the state (non-finite numbers, runaway values); `[]` when healthy.


## 0.48.0.dev1 -- the brain sleeps (2026-11-26)

- **`brain.night()`** consolidates the day: every episode the brain kept by day is written into its long-term memory
  and the day's store is emptied. Shorter days are remembered better, so call it as often as suits you.
- **`brain.sleep_pressure`** says how full the day's store is (0 to 1); a full store forces a night by itself, so
  nothing is lost if you never call one.
- A whole brain's actions are unchanged by this release until its first night.


## 0.47.0.dev1 -- the brain in charge of what plugs into it (2026-11-25)

- **`ubrain.agents.AgentPort`:** other AI systems as the brain's advisers. An agent is anything with
  `propose(request) -> {"text": ...}`. The brain calls one only when it asks, treats the reply as a proposal, learns
  whom to trust from how proposals turn out (`port.outcome(call, value)`), and stops at a daily budget. ubrain holds
  no keys and ships no adapter for any hosted service: bring your own.
- **`ubrain.owner.Owner`:** you above the brain -- commands, a policy (whether agents may be called, the budget,
  actions it may never take alone), a log of every command and decision, and `state()` for a console.
- **`ubrain.select.Lexicon`:** the brain names what it has received (a sentence, a picture, a movement): `add(item,
  code)` while it learns, `select(code)` to say the nearest.


## 0.46.0.dev3 -- on PyPI (2026-11-15)

- `uv add "ubrain==0.46.0.dev3"` or `pip install --pre ubrain`: compiled wheels for Windows, macOS and Linux. The
  robot, the examples and the docs stay in the GitHub repository.


## 0.46.0.dev2 -- a body without a cue (2026-11-15)

- **A fix:** a whole brain with a `body` but no `cue` no longer stops at its first tick; without a cue there is nothing
  to brace for, so the brain simply walks to its goal.


## 0.46.0.dev1 -- the whole brain takes the body (2026-11-15)

- **Four new port classes for `Brain()`:** `body` (the body's sensing, a vector), `cue` (an event to time, such as a
  tone before a push), `goal` (the walk you want) and `command` (the walk the brain sends: the goal plus the
  cerebellum's timed counter-move). The whole brain drives the simulated G1 humanoid:
  `ubrain.bodies.g1.G1(hello).attach(brain)` adds the streams; see `examples/04_g1_brace.py`.


## Earlier versions

Each earlier version's notes are on its release on GitHub (the tags `ubrain-0.45.0.dev1` and before).
