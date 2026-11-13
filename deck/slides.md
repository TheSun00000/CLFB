id: title
layout: title
title: Continual learning with Behavioral Foundation Models
status: draft

text:
  Encoding a stream of reward tasks at fixed rank, without invalidating earlier latents
bullets:
  - Author name
  - Group meeting, 2026-11

---

id: problem
layout: bullets
section: Problem
title: Tasks arrive one at a time
status: draft

bullets:
  - A pretrained FB model gives a forward embedding $F(s,a,z)$ and a backward embedding $B(s)$
  - A reward $r$ is encoded as a latent $z_r = \mathbb{E}_s[r(s)\,B(s)]$
  - Tasks $r_1, \dots, r_K$ arrive in a stream, one stage per task
  - Goal: encode new rewards at fixed rank $d$ while the latents of earlier tasks stay valid
callout:
  Updating $B$ for a new task changes the basis, so stored latents $z_j$ silently stop meaning what they meant.
notes:
  Say what "valid" means: the policy and Q estimated from the stored z_j must stay close to the ones before the update.

> [CLAUDE] "Valid" is not defined on this slide; method.md also leaves it implicit. A one-line definition (e.g. Q error on old tasks) would help the next slides.

---

id: stage-objective
layout: equation
section: Method
title: Stage $k$ objective
status: draft

eq:
  \mathcal{L}_k = \mathcal{L}_{\mathrm{FB}} + \lambda\,\mathcal{L}_{\mathrm{rec}}(r_k) + \mu_B\,\mathcal{R}^B + \mu_Q\,\mathcal{R}^Q
eq-label: the old model $\theta_{k-1}$ is frozen during stage $k$
bullets:
  - $\mathcal{L}_{\mathrm{FB}}$: the usual FB loss, so the model keeps working on the pretraining tasks
  - $\mathcal{L}_{\mathrm{rec}}$: regression of the normalized reward $\bar r_k$ on $B_\theta$ over the labeled set $D_k$
  - $\mathcal{R}^B$: keeps the old basis recoverable from the new one
  - $\mathcal{R}^Q$: matches old and new values on the re-encoded old latents
callout:
  Only $d$ numbers per task are stored.
detail:
  Notation. $\theta_k$: model after stage $k$, $\theta_{old}=\theta_{k-1}$. $d$: latent dimension (fixed). $\Sigma_\theta=E[B_\theta B_\theta^\top]$. $T=A_\theta\Sigma_{old}^{-1}$ carries an old latent into the new basis. $\bar r_k$, $D_k$: normalized reward of task $k$ and its labeled set.

---

