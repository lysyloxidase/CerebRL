# CerebRL

<p align="center">
  <strong>Learning machines inspired by the brain's most remarkable adaptive control system.</strong>
</p>

<p align="center">
  <em>Biologically grounded cerebellar reinforcement learning — from neural circuits to adaptive intelligence.</em>
</p>

<p align="center">
  <a href="https://github.com/zharia/CerebRL/actions/workflows/ci-python.yml"><img src="https://github.com/zharia/CerebRL/actions/workflows/ci-python.yml/badge.svg" alt="Python CI"></a>
  <a href="https://github.com/zharia/CerebRL/actions/workflows/ci-rust.yml"><img src="https://github.com/zharia/CerebRL/actions/workflows/ci-rust.yml/badge.svg" alt="Rust CI"></a>
  <a href="https://github.com/zharia/CerebRL/actions/workflows/ci-frontend.yml"><img src="https://github.com/zharia/CerebRL/actions/workflows/ci-frontend.yml/badge.svg" alt="Frontend CI"></a>
  <img src="https://img.shields.io/badge/domain-neuro--inspired%20AI-7857C5" alt="Neuro-inspired AI">
  <img src="https://img.shields.io/badge/status-research%20prototype-orange" alt="Research prototype">
  <img src="https://img.shields.io/badge/license-MIT-blue" alt="MIT License">
</p>

---

## Intelligence, with a biological point of departure

Most reinforcement-learning systems learn by repeatedly trying actions, receiving rewards, and adjusting their behaviour. They can be remarkably capable, but their learning machinery is generally derived from mathematical abstractions rather than the organisation of a biological nervous system.

**CerebRL explores a different approach: what if reinforcement learning could learn from the architecture and learning mechanisms of the cerebellum?**

The cerebellum is a highly specialised neural system involved in coordination, timing, prediction and the continual refinement of movement. It helps biological organisms anticipate the consequences of actions and correct errors as behaviour unfolds.

CerebRL is a research platform for translating some of those principles into computational intelligence.

It combines a conventional actor–critic reinforcement-learning architecture with a spiking, biologically structured cerebellar forward model. The resulting hybrid system is designed to let a conventional learning agent propose an action while a cerebellar circuit learns to predict and refine that action.

The project models the cerebello-cortical pathway, including the interaction between the motor cortex, pontine nuclei, mossy fibres, granular layer, parallel fibres, Purkinje cells, deep cerebellar nuclei, thalamus and inferior olive.

This is not simply an artificial neural network with a biological name. The research direction is to preserve meaningful cell identities, circuit organisation, synaptic mechanisms and learning signals so that computational experiments can be connected to biological hypotheses.

## In plain English: what does CerebRL actually do?

Imagine learning to ride a bicycle.

You do not calculate every muscle movement from first principles. Your brain develops an increasingly accurate sense of what will happen when you lean, turn, pedal or brake. When the result differs from what you expected, your nervous system uses that error to improve the next attempt.

The cerebellum is central to this kind of predictive adaptation.

Now imagine teaching a robot, autonomous vehicle or simulated agent to behave in a similar fashion.

A conventional reinforcement-learning system might learn which actions produce the greatest reward. CerebRL adds another layer: a model inspired by the cerebellum that learns how actions affect outcomes and how to refine them.

In simplified terms:

1. The main learning agent decides what to do.
2. The cerebellar model predicts and evaluates the consequences.
3. Neural learning signals help the cerebellar circuit adapt.
4. The circuit produces a correction to refine the original action.
5. The system repeats the process, improving through experience.

The ambition is to combine the broad decision-making capabilities of reinforcement learning with the predictive, error-driven adaptation associated with biological motor learning.

That could be useful wherever an intelligent system needs to become more precise, responsive and adaptable through interaction with a changing environment.

## What makes CerebRL different?

### 1. A cerebellum that is part of the learning architecture

The cerebellar circuit is not merely an explanatory visualisation or a post-processing metaphor. It is represented as a computational component of the hybrid agent.

The architecture explicitly models the pathway:

`M1 \rightarrow Pons \rightarrow MF \rightarrow GrC \rightarrow PF \rightarrow PC \rightarrow DCN \rightarrow VL \rightarrow M1`

The inferior olive supplies climbing-fibre teaching signals, while the deep cerebellar nuclei participate in the circuit's output and feedback dynamics.

### 2. Neural mechanisms rather than a black-box approximation

CerebRL includes distinct computational models for Purkinje, granule, Golgi, stellate, basket, unipolar brush, deep cerebellar nuclei, inferior olive, pontine relay, motor-cortex and thalamic relay neurons.

A literature-informed parameter atlas records the provenance of neuronal parameters. The architecture also represents multiple plasticity sites and their associated learning mechanisms.

This creates a framework in which researchers can ask not only whether a learning system performs better, but also which biological mechanisms might account for the observed behaviour.

### 3. Sparse expansion and biologically gated learning

One central modelling idea is the granular layer's sparse expansion of relatively low-dimensional input into a much larger parallel-fibre representation.

Purkinje cells learn a readout from this representation, with climbing-fibre teaching signals providing biologically motivated learning modulation.

The project explores three-factor plasticity, reward-prediction-error signalling and interactions between cerebellar and cortical learning.

### 4. A hybrid rather than an either/or approach

CerebRL does not require abandoning established reinforcement-learning methods.

Its actor–critic scaffold accommodates SAC-, PPO- and TD3-style approaches, while the cerebellar component provides an additional action-refinement pathway. Dreamer-style imagined rollouts and complementary training scaffolds are also represented in the research architecture.

The goal is to investigate how biological structure and modern machine-learning techniques can complement one another.

### 5. A bridge between artificial intelligence and computational neuroscience

The same underlying architecture supports several research directions:

- Motor learning and adaptive control.
- Cerebellar disease modelling.
- Mechanism-oriented pharmacological screening.
- Toxicological perturbation studies.
- Neuromorphic computing and deployment research.

That breadth is important: the project is intended to be more than another reinforcement-learning implementation.

---

## Why this could help make the world better

CerebRL sits at an interesting intersection of artificial intelligence, neuroscience and computational biology. Its potential value extends beyond improving the performance of an individual learning algorithm.

### More adaptive machines

Robots, autonomous systems and assistive technologies must operate in environments that are unpredictable and continually changing.

Biologically inspired predictive control and error-driven adaptation could contribute to systems that learn more naturally from interaction, compensate for disturbances and refine their behaviour without requiring every situation to be explicitly programmed.

Applications worth investigating include robotic manipulation, prosthetics, rehabilitation technologies and precision control systems.

### Better computational models of neurological disorders

Cerebellar dysfunction is implicated in a range of neurological conditions, including spinocerebellar ataxias.

By representing identifiable neuronal populations, ion-channel parameters and circuit interactions, CerebRL provides a foundation for investigating how specific biological perturbations might affect neural activity and behaviour.

The project includes research scaffolding for SCA1, SCA2, SCA3, SCA6 and SCA14.

The long-term opportunity is to move beyond treating neurological disease as a collection of symptoms and investigate how changes at the cellular and circuit levels propagate into functional impairment.

### More efficient exploration of potential treatments

Experimental pharmacology can be expensive, slow and difficult to scale.

Computational models can help researchers explore hypotheses, identify potentially important mechanisms and prioritise experiments.

CerebRL includes in-silico screening and toxicological modelling interfaces intended to explore how compounds and biological perturbations affect cerebellar function.

These models are research tools, not substitutes for laboratory experiments, clinical trials or medical judgement. Their value lies in helping formulate and test hypotheses more systematically.

### A new perspective on machine intelligence

Perhaps the most interesting contribution is conceptual.

Biological intelligence did not emerge from gradient descent over a conventional neural network. It evolved through specialised neural systems, feedback loops, prediction, plasticity and interactions between different regions of the nervous system.

CerebRL investigates whether some of these organisational principles can provide useful alternatives or complements to conventional artificial intelligence architectures.

If successful, this direction could contribute to more efficient, robust and interpretable adaptive systems.

**The larger ambition is to learn from how nature actually builds intelligence, rather than assuming that intelligence must be built exclusively from the abstractions we already know how to optimise.**

## Architecture

CerebRL combines two interacting learning systems.

```text
CLASSICAL REINFORCEMENT-LEARNING OUTER LOOP

  State
    |
    v
  Actor ---------> Raw action ---------> Environment
    ^                                      |
    |                                      v
  Critic <--------- Reward, next state, TD error


BIOLOGICALLY INSPIRED CEREBELLAR INNER LOOP

  M1 layer 5
      |
      v
  Pontine relay
      |
      v
  Mossy fibres
      |
      v
  Granule cells (sparse expansion)
      |
      v
  Parallel fibres
      |
      v
  Purkinje cells (learned readout)
      |
      v
  Deep cerebellar nuclei (DCN)
      |
      v
  VL thalamus
      |
      v
  Motor cortex (refined action)


TEACHING AND FEEDBACK

  Critic TD / reward-prediction error
      |
      v
  Inferior olive
      |
      v
  Climbing fibres
      |
      v
  Purkinje-cell learning

  DCN inhibitory feedback ------> Inferior-olive gain control
```

The actor–critic system provides the reinforcement-learning context. The cerebellar circuit provides a structured mechanism for learning predictive corrections.

The current research model targets the short-latency cerebello-cortical correction pathway, with a 10–25 ms biological timing objective. This is a modelling target, not a claim that the present software has demonstrated biological real-time performance.

## What is implemented

CerebRL is organised as a modular monorepo.

| Area | Capabilities |
|---|---|
| Neuron models | Cell-type-specific models, receptor kinetics and parameter atlas |
| Circuit | Microzone assembly and cerebello-cortical loop |
| Reinforcement learning | Hybrid actor–critic, cerebellar correction, CF-RPE and training scaffolds |
| Computational biology | Disease, drug-screening and toxicology research modules |
| Benchmarks | Deterministic validation contracts, ablations and falsifiable predictions |
| Rust kernels | Sparse connectivity and spike-propagation kernel implementation |
| API | FastAPI health endpoint and service scaffold |
| Web | Next.js/React visualisation component package |
| CLI | Command-line entrypoint scaffold |

### Monorepo layout

```text
packages/
  neurons/      Cell models, receptor kinetics, parameter atlas
  circuit/      Microzone and full cerebello-cortical loop
  rl/           Hybrid actor-critic, CF-RPE, Dreamer and training
  biology/      SCA, drug-screen, toxicology and phenotype modules
  benchmarks/   Benchmarks, ablations, visualisation and NIR contracts
  kernels_rs/   Rust sparse connectivity and spike propagation kernels

apps/
  api/          FastAPI service scaffold
  web/          Next.js/React visualisation components
  cli/          Command-line entrypoint scaffold

docs/           Architecture, neuron atlas, plasticity, anatomy and theory
data/           Parameter and connectivity JSON assets
```

## Getting started

### Requirements

- Python 3
- Git
- A Rust toolchain for Rust kernel development
- Node.js and npm for frontend development

### Installation

```bash
git clone https://github.com/zharia/CerebRL.git
cd CerebRL

python3 -m venv .venv
./.venv/bin/python -m pip install -U pip pytest ruff pyright

./.venv/bin/python -m pip install -e \
  packages/neurons \
  -e packages/circuit \
  -e packages/rl \
  -e packages/biology \
  -e packages/benchmarks
```

### Run the core validation suite

```bash
./.venv/bin/python -m pytest \
  packages/neurons \
  packages/circuit \
  packages/rl \
  packages/biology \
  packages/benchmarks -q

./.venv/bin/python -m ruff check \
  packages/neurons \
  packages/circuit \
  packages/rl \
  packages/biology \
  packages/benchmarks
```

### Run the API health endpoint

```bash
./.venv/bin/python -m pip install fastapi uvicorn
./.venv/bin/python -m uvicorn apps.api.main:app \
  --host 127.0.0.1 --port 8000

curl http://127.0.0.1:8000/health
```

### Frontend typecheck

```bash
cd apps/web
npm install
npm run typecheck
```

## Example: a hybrid learning agent

```python
from cerebrl_rl.environments import mountain_car_env
from cerebrl_rl.hybrid_agent import CerebRLAgent

agent = CerebRLAgent(
    mountain_car_env(),
    cerebellar_scale="minimal",
)

state = (0.1, -0.2)
trace = agent.act_with_trace(state)

print("Raw action:", trace.raw_action)
print("Cerebellar correction:", trace.cerebellar_correction)
print("Corrected action:", trace.corrected_action)
```

The action trace makes the distinction between the actor's initial decision and the cerebellar correction observable.

## Research applications

### Cerebellar disease modelling

The biology package includes research scaffolding for spinocerebellar ataxias, including SCA1, SCA2, SCA3, SCA6 and SCA14.

The objective is to connect disease-associated perturbations to cellular and circuit-level changes, and then investigate their possible functional consequences.

### In-silico pharmacological screening

The project includes interfaces for exploring compounds such as riluzole, chlorzoxazone, 4-aminopyridine and acetazolamide.

These are computational research explorations. A modelled recovery score or statistical result is not evidence of clinical efficacy.

### Toxicology

Dose-response modelling interfaces cover perturbations involving mercury, lead, manganese, ethanol and phenytoin.

### Tremor modelling

Harmaline-related modelling explores inferior-olive synchrony and deep cerebellar nuclei oscillatory behaviour.

## Plasticity: six sites of investigation

CerebRL represents multiple candidate mechanisms through which learning may be distributed across the circuit:

1. **Parallel fibre → Purkinje cell:** climbing-fibre-gated three-factor LTD/LTP.
2. **Parallel fibre → molecular-layer interneuron:** climbing-fibre-gated bidirectional value update.
3. **Mossy fibre → granule cell:** NMDA-dependent representation tuning.
4. **Mossy fibre → deep cerebellar nuclei:** rebound-driven consolidation.
5. **Purkinje cell → deep cerebellar nuclei:** rebound-gated inhibitory plasticity.
6. **Inferior-olive gap junctions:** activity-dependent synchrony control.

These mechanisms are explicit research hypotheses and computational abstractions. Their inclusion does not imply that every mechanism or parameterisation has been experimentally validated in this implementation.

## Benchmarks and falsifiable predictions

CerebRL treats scientific claims as things to test, not slogans to repeat.

The benchmark package defines deterministic validation contracts for:

- Mountain-Car sample efficiency.
- Eyeblink conditioning and reference-curve behaviour.
- Reaching-task trajectory smoothness.
- Harmaline-related oscillatory signatures.
- SCA6-associated Purkinje-cell electrophysiological changes.

The current benchmark layer verifies implementation contracts and expected metric behaviour. Its configured targets are not equivalent to results from completed large-scale experiments or independent biological validation.

The research programme includes several falsifiable predictions:

1. **Climbing-fibre reward-prediction error matters:** ablating the CF-RPE channel should impair reinforcement learning while preserving relevant supervised adaptation.
2. **DCN-to-inferior-olive feedback regulates learning:** blocking the feedback should produce unstable or oscillatory overcorrection.
3. **Microzone modularity supports transfer:** modular cerebellar representations should enable faster transfer between reaching and tracking than an unstructured baseline.
4. **SCA6 perturbation affects Purkinje dynamics:** reducing CaV2.1 function should increase Purkinje inter-spike-interval variability within the model's target range.

Executable checks are located in:

- `packages/benchmarks/src/cerebrl_bench/predictions.py`
- `packages/benchmarks/tests/test_phase7_final_gates.py`

## Neuromorphic computing

The architecture also explores a path towards specialised neuromorphic hardware.

The benchmark package includes deployment metadata and research targets for:

- **SpiNNaker-2:** large-scale microzone deployment.
- **Loihi-2:** on-chip three-factor learning and graded-spike support.
- **BrainScaleS-2:** accelerated parameter exploration.

These are deployment targets and interface contracts, not claims of completed hardware deployment.

See `packages/benchmarks/src/cerebrl_bench/neuromorphic.py`.

## Research foundations

CerebRL draws on computational neuroscience, cerebellar physiology, reinforcement learning and biologically inspired learning theory.

The project emphasises traceable parameter provenance, explicit circuit structure, testable mechanisms and falsifiable predictions. The documentation and source code are intended to make the modelling assumptions inspectable and open to challenge.

Relevant starting points within the repository include:

- `docs/` — architecture, anatomy, theory and plasticity.
- `packages/neurons/` — neuron models and parameter provenance.
- `packages/circuit/` — circuit construction and connectivity.
- `packages/rl/` — hybrid learning architecture.
- `packages/benchmarks/` — validation contracts and predictions.

## Project status and scientific scope

**CerebRL is an evolving research prototype.**

The repository establishes a biologically structured architecture, computational interfaces, deterministic simulators and validation contracts. The next stage is to deepen simulator integration, including larger-scale Brian2, NEST or SpikingJelly experiments, and to conduct reproducible reinforcement-learning and biological validation studies.

It is important to distinguish three levels of evidence:

- **Implemented:** code, models and interfaces present in the repository.
- **Contract-tested:** deterministic checks that verify specified behaviours and metrics.
- **Experimentally validated:** results obtained through appropriately designed, reproducible experiments.

The project is ambitious precisely because it makes these distinctions visible. Its purpose is to create a foundation on which increasingly rigorous computational and experimental work can be built.

## Contributing

Contributions are welcome from developers, computational neuroscientists, machine-learning researchers and anyone interested in biologically inspired intelligence.

Particularly valuable contributions include:

- Neuron and synapse models with traceable literature provenance.
- Circuit-level validation against experimental observations.
- Reproducible reinforcement-learning comparisons and ablations.
- Simulator and neuromorphic backend integrations.
- Disease and pharmacological modelling grounded in published evidence.
- Documentation that makes the science accessible without sacrificing precision.

## License

CerebRL is released under the MIT License. See [LICENSE](LICENSE).

---

<p align="center">
  <strong>Build intelligence by learning from intelligence.</strong><br>
  <em>Understand the circuit. Test the mechanism. Improve the model.</em>
</p>
