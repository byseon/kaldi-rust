# LF-MMI denominator computation

`scaled.rs` evaluates frame-synchronous denominator paths with per-frame scaling and accumulates PDF posteriors for differentiation. The parent module also implements the reference log-domain calculation and numerator graphs. The chain trainer uses their log-probability difference and corresponding derivatives. [Parent module](../chain_objective.rs)
