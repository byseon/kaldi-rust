# Kaldi command inventory

kaldi-rust 0.1.0a10: 152/519 Kaldi command names, 367 missing.

Source: [Kaldi executable directories](https://github.com/kaldi-asr/kaldi/tree/e02e35f0254bb033fab73d1df99fc34123e31d56/src), including conditional Make and CMake targets. CMake also builds `apply-cmvn-online-cuda`. Installed names are executable console scripts owned by the selected wheel. Option coverage, model types and numerical agreement require execution tests.

| Directory | Upstream | In wheel | Missing |
| --- | ---: | ---: | ---: |
| `bin` | 75 | 43 | 32 |
| `chainbin` | 19 | 11 | 8 |
| `cudadecoderbin` | 3 | 0 | 3 |
| `cudafeatbin` | 8 | 0 | 8 |
| `featbin` | 48 | 20 | 28 |
| `fgmmbin` | 12 | 0 | 12 |
| `fstbin` | 21 | 9 | 12 |
| `gmmbin` | 73 | 28 | 45 |
| `ivectorbin` | 27 | 4 | 23 |
| `kwsbin` | 7 | 0 | 7 |
| `latbin` | 59 | 20 | 39 |
| `lmbin` | 2 | 2 | 0 |
| `nnet2bin` | 49 | 1 | 48 |
| `nnet3bin` | 46 | 12 | 34 |
| `nnetbin` | 19 | 0 | 19 |
| `online2bin` | 16 | 2 | 14 |
| `onlinebin` | 6 | 0 | 6 |
| `rnnlmbin` | 6 | 0 | 6 |
| `sgmm2bin` | 21 | 0 | 21 |
| `tfrnnlmbin` | 2 | 0 | 2 |

## Missing from `bin`

`align-equal`, `align-mapped`, `analyze-counts`, `build-pfile-from-ali`, `build-tree-two-level`, `compare-int-vector`, `compile-graph`, `compile-train-graphs-fsts`, `compile-train-graphs-without-lexicon`, `copy-gselect`, `decode-faster`, `decode-faster-mapped`, `draw-tree`, `get-post-on-ali`, `latgen-faster-mapped`, `latgen-faster-mapped-parallel`, `latgen-incremental-mapped`, `logprob-to-post`, `make-ilabel-transducer`, `make-pdf-to-tid-transducer`, `matrix-max`, `matrix-sum-rows`, `phones-to-prons`, `post-to-smat`, `post-to-tacc`, `prob-to-post`, `prons-to-wordali`, `show-alignments`, `show-transitions`, `sum-matrices`, `sum-mllt-accs`, `transform-vec`

## Missing from `chainbin`

`chain-make-num-fst-e2e`, `nnet3-chain-add-post-to-egs`, `nnet3-chain-combine`, `nnet3-chain-compute-post`, `nnet3-chain-compute-prob`, `nnet3-chain-e2e-get-egs`, `nnet3-chain-normalize-egs`, `nnet3-chain-subset-egs`

## Missing from `cudadecoderbin`

`batched-wav-nnet3-cuda`, `batched-wav-nnet3-cuda-online`, `batched-wav-nnet3-cuda2`

## Missing from `cudafeatbin`

`apply-batched-cmvn-online-cuda`, `apply-cmvn-online-cuda`, `compute-fbank-feats-cuda`, `compute-fbank-online-batched-cuda`, `compute-mfcc-feats-cuda`, `compute-mfcc-online-batched-cuda`, `compute-online-feats-batched-cuda`, `compute-online-feats-cuda`

## Missing from `featbin`

`append-post-to-feats`, `append-vector-to-feats`, `apply-cmvn-sliding`, `compare-feats`, `compute-cmvn-stats-two-channel`, `compute-fbank-feats`, `compute-plp-feats`, `compute-spectrogram-feats`, `copy-feats-to-htk`, `copy-feats-to-sphinx`, `extend-transform-dim`, `extract-feature-segments`, `extract-segments`, `fmpe-acc-stats`, `fmpe-apply-transform`, `fmpe-est`, `fmpe-init`, `fmpe-sum-accs`, `get-full-lda-mat`, `interpolate-pitch`, `modify-cmvn-stats`, `multiply-vectors`, `paste-vectors`, `post-to-feats`, `process-pitch-feats`, `wav-copy`, `wav-reverberate`, `wav-to-duration`

## Missing from `fgmmbin`

`fgmm-global-acc-stats`, `fgmm-global-acc-stats-post`, `fgmm-global-copy`, `fgmm-global-est`, `fgmm-global-get-frame-likes`, `fgmm-global-gselect-to-post`, `fgmm-global-info`, `fgmm-global-init-from-accs`, `fgmm-global-merge`, `fgmm-global-sum-accs`, `fgmm-global-to-gmm`, `fgmm-gselect`

## Missing from `fstbin`

`fstaddsubsequentialloop`, `fstcopy`, `fstdeterminizelog`, `fstmakecontextfst`, `fstmakecontextsyms`, `fstphicompose`, `fstrand`, `fsts-concat`, `fsts-project`, `fsts-to-transcripts`, `fsts-union`, `make-grammar-fst`

## Missing from `gmmbin`

`gmm-acc-mllt-global`, `gmm-adapt-map`, `gmm-align`, `gmm-basis-fmllr-accs`, `gmm-basis-fmllr-accs-gpost`, `gmm-basis-fmllr-training`, `gmm-copy`, `gmm-decode-biglm-faster`, `gmm-decode-faster-regtree-fmllr`, `gmm-decode-faster-regtree-mllr`, `gmm-decode-simple`, `gmm-est-basis-fmllr`, `gmm-est-basis-fmllr-gpost`, `gmm-est-fmllr-global`, `gmm-est-fmllr-raw`, `gmm-est-fmllr-raw-gpost`, `gmm-est-gaussians-ebw`, `gmm-est-lvtln-trans`, `gmm-est-map`, `gmm-est-regtree-fmllr`, `gmm-est-regtree-fmllr-ali`, `gmm-est-regtree-mllr`, `gmm-est-rescale`, `gmm-est-weights-ebw`, `gmm-fmpe-acc-stats`, `gmm-get-stats-deriv`, `gmm-global-acc-stats-twofeats`, `gmm-global-copy`, `gmm-global-est-fmllr`, `gmm-global-est-lvtln-trans`, `gmm-global-get-frame-likes`, `gmm-global-gselect-to-post`, `gmm-global-info`, `gmm-init-biphone`, `gmm-init-lvtln`, `gmm-init-model-flat`, `gmm-ismooth-stats`, `gmm-latgen-biglm-faster`, `gmm-latgen-faster-parallel`, `gmm-latgen-faster-regtree-fmllr`, `gmm-latgen-map`, `gmm-latgen-simple`, `gmm-make-regtree`, `gmm-train-lvtln-special`, `gmm-transform-means-global`

## Missing from `ivectorbin`

`agglomerative-cluster`, `compute-eer`, `compute-vad`, `compute-vad-from-frame-likes`, `ivector-adapt-plda`, `ivector-compute-dot-products`, `ivector-compute-lda`, `ivector-compute-plda`, `ivector-copy-plda`, `ivector-extract`, `ivector-extract-online`, `ivector-extractor-copy`, `ivector-mean`, `ivector-normalize-length`, `ivector-plda-scoring`, `ivector-plda-scoring-dense`, `ivector-subtract-global-mean`, `ivector-transform`, `logistic-regression-copy`, `logistic-regression-eval`, `logistic-regression-train`, `merge-vads`, `select-voiced-frames`

## Missing from `kwsbin`

`compute-atwv`, `generate-proxy-keywords`, `kws-index-union`, `kws-search`, `lattice-to-kws-index`, `print-proxy-keywords`, `transcripts-to-fsts`

## Missing from `latbin`

`lattice-add-nnlmscore`, `lattice-align-words-lexicon`, `lattice-arc-post`, `lattice-boost-ali`, `lattice-combine`, `lattice-confidence`, `lattice-copy`, `lattice-copy-backoff`, `lattice-depth`, `lattice-determinize-non-compact`, `lattice-determinize-phone-pruned`, `lattice-determinize-phone-pruned-parallel`, `lattice-determinize-pruned-parallel`, `lattice-difference`, `lattice-equivalent`, `lattice-expand`, `lattice-expand-ngram`, `lattice-interp`, `lattice-limit-depth`, `lattice-lmrescore-kaldi-rnnlm`, `lattice-lmrescore-kaldi-rnnlm-pruned`, `lattice-lmrescore-pruned`, `lattice-lmrescore-rnnlm`, `lattice-mbr-decode`, `lattice-minimize`, `lattice-path-cover`, `lattice-project`, `lattice-push`, `lattice-rescore-mapped`, `lattice-reverse`, `lattice-rmali`, `lattice-to-ctm-conf`, `lattice-to-fst`, `lattice-to-mpe-post`, `lattice-to-nbest`, `lattice-to-smbr-post`, `lattice-union`, `nbest-to-lattice`, `nbest-to-linear`

## Missing from `nnet2bin`

`nnet-adjust-priors`, `nnet-align-compiled`, `nnet-am-average`, `nnet-am-compute`, `nnet-am-copy`, `nnet-am-fix`, `nnet-am-info`, `nnet-am-init`, `nnet-am-mixup`, `nnet-am-reinitialize`, `nnet-am-switch-preconditioning`, `nnet-am-widen`, `nnet-combine`, `nnet-combine-egs-discriminative`, `nnet-combine-fast`, `nnet-compare-hash-discriminative`, `nnet-compute`, `nnet-compute-from-egs`, `nnet-compute-prob`, `nnet-copy-egs`, `nnet-copy-egs-discriminative`, `nnet-get-egs`, `nnet-get-egs-discriminative`, `nnet-get-feature-transform-multi`, `nnet-get-weighted-egs`, `nnet-init`, `nnet-insert`, `nnet-latgen-faster`, `nnet-latgen-faster-parallel`, `nnet-modify-learning-rates`, `nnet-normalize-stddev`, `nnet-relabel-egs`, `nnet-replace-last-layers`, `nnet-show-progress`, `nnet-shuffle-egs`, `nnet-shuffle-egs-discriminative`, `nnet-subset-egs`, `nnet-to-raw-nnet`, `nnet-train-discriminative-parallel`, `nnet-train-discriminative-simple`, `nnet-train-ensemble`, `nnet-train-parallel`, `nnet-train-simple`, `nnet-train-transitions`, `nnet1-to-raw-nnet`, `raw-nnet-concat`, `raw-nnet-copy`, `raw-nnet-info`

## Missing from `nnet3bin`

`cuda-compiled`, `cuda-gpu-available`, `nnet3-acc-lda-stats`, `nnet3-align-compiled`, `nnet3-am-train-transitions`, `nnet3-combine`, `nnet3-compute-batch`, `nnet3-compute-from-egs`, `nnet3-compute-prob`, `nnet3-copy-egs`, `nnet3-discriminative-compute-from-egs`, `nnet3-discriminative-compute-objf`, `nnet3-discriminative-copy-egs`, `nnet3-discriminative-get-egs`, `nnet3-discriminative-merge-egs`, `nnet3-discriminative-shuffle-egs`, `nnet3-discriminative-subset-egs`, `nnet3-discriminative-train`, `nnet3-egs-augment-image`, `nnet3-get-egs`, `nnet3-get-egs-dense-targets`, `nnet3-get-egs-simple`, `nnet3-latgen-faster-batch`, `nnet3-latgen-faster-lookahead`, `nnet3-latgen-faster-looped`, `nnet3-latgen-faster-looped-parallel`, `nnet3-latgen-grammar`, `nnet3-merge-egs`, `nnet3-shuffle-egs`, `nnet3-subset-egs`, `nnet3-train`, `nnet3-xvector-compute`, `nnet3-xvector-compute-batched`, `nnet3-xvector-get-egs`

## Missing from `nnetbin`

`cmvn-to-nnet`, `feat-to-post`, `nnet-concat`, `nnet-copy`, `nnet-forward`, `nnet-info`, `nnet-initialize`, `nnet-set-learnrate`, `nnet-train-frmshuff`, `nnet-train-mmi-sequential`, `nnet-train-mpe-sequential`, `nnet-train-multistream`, `nnet-train-multistream-perutt`, `nnet-train-perutt`, `paste-post`, `rbm-convert-to-nnet`, `rbm-train-cd1-frmshuff`, `train-transitions`, `transf-to-nnet`

## Missing from `online2bin`

`compress-uncompress-speex`, `extend-wav-with-silence`, `ivector-randomize`, `online2-tcp-nnet3-decode-faster`, `online2-tcp-nnet3-decode-faster-emscripten`, `online2-wav-dump-features`, `online2-wav-gmm-latgen-faster`, `online2-wav-nnet2-am-compute`, `online2-wav-nnet2-latgen-faster`, `online2-wav-nnet2-latgen-threaded`, `online2-wav-nnet3-latgen-faster`, `online2-wav-nnet3-latgen-grammar`, `online2-wav-nnet3-latgen-incremental`, `online2-wav-nnet3-wake-word-decoder-faster`

## Missing from `onlinebin`

`online-audio-client`, `online-audio-server-decode-faster`, `online-gmm-decode-faster`, `online-net-client`, `online-server-gmm-decode-faster`, `online-wav-gmm-decode-faster`

## Missing from `rnnlmbin`

`rnnlm-compute-prob`, `rnnlm-get-egs`, `rnnlm-get-sampling-lm`, `rnnlm-get-word-embedding`, `rnnlm-sentence-probs`, `rnnlm-train`

## Missing from `sgmm2bin`

`init-ubm`, `sgmm2-acc-stats`, `sgmm2-acc-stats-gpost`, `sgmm2-acc-stats2`, `sgmm2-align-compiled`, `sgmm2-comp-prexform`, `sgmm2-copy`, `sgmm2-est`, `sgmm2-est-ebw`, `sgmm2-est-fmllr`, `sgmm2-est-spkvecs`, `sgmm2-est-spkvecs-gpost`, `sgmm2-gselect`, `sgmm2-info`, `sgmm2-init`, `sgmm2-latgen-faster`, `sgmm2-latgen-faster-parallel`, `sgmm2-post-to-gpost`, `sgmm2-project`, `sgmm2-rescore-lattice`, `sgmm2-sum-accs`

## Missing from `tfrnnlmbin`

`lattice-lmrescore-tf-rnnlm`, `lattice-lmrescore-tf-rnnlm-pruned`

## Installed Kaldi names

`acc-lda`, `acc-tree-stats`, `add-deltas`, `add-deltas-sdc`, `add-self-loops`, `ali-to-pdf`, `ali-to-phones`, `ali-to-post`, `align-compiled-mapped`, `align-equal-compiled`, `align-text`, `am-info`, `apply-cmvn`, `apply-cmvn-online`, `arpa-to-const-arpa`, `arpa2fst`, `build-tree`, `chain-est-phone-lm`, `chain-get-supervision`, `chain-make-den-fst`, `cluster-phones`, `compile-questions`, `compile-train-graphs`, `compose-transforms`, `compute-and-process-kaldi-pitch-feats`, `compute-cmvn-stats`, `compute-gop`, `compute-kaldi-pitch-feats`, `compute-mfcc-feats`, `compute-wer`, `compute-wer-bootci`, `concat-feats`, `convert-ali`, `copy-feats`, `copy-int-vector`, `copy-matrix`, `copy-post`, `copy-transition-model`, `copy-tree`, `copy-vector`, `est-lda`, `est-mllt`, `est-pca`, `feat-to-dim`, `feat-to-len`, `fstaddselfloops`, `fstcomposecontext`, `fstdeterminizestar`, `fstisstochastic`, `fstminimizeencoded`, `fstpushspecial`, `fstrmepslocal`, `fstrmsymbols`, `fsttablecompose`, `gmm-acc-mllt`, `gmm-acc-stats`, `gmm-acc-stats-ali`, `gmm-acc-stats-twofeats`, `gmm-acc-stats2`, `gmm-align-compiled`, `gmm-boost-silence`, `gmm-compute-likes`, `gmm-decode-faster`, `gmm-est`, `gmm-est-fmllr`, `gmm-est-fmllr-gpost`, `gmm-global-acc-stats`, `gmm-global-est`, `gmm-global-get-post`, `gmm-global-init-from-feats`, `gmm-global-sum-accs`, `gmm-global-to-fgmm`, `gmm-gselect`, `gmm-info`, `gmm-init-model`, `gmm-init-mono`, `gmm-latgen-faster`, `gmm-mixup`, `gmm-post-to-gpost`, `gmm-rescore-lattice`, `gmm-sum-accs`, `gmm-transform-means`, `hmm-info`, `ivector-extract-online2`, `ivector-extractor-acc-stats`, `ivector-extractor-est`, `ivector-extractor-init`, `ivector-extractor-sum-accs`, `lattice-1best`, `lattice-add-penalty`, `lattice-add-trans-probs`, `lattice-align-phones`, `lattice-align-words`, `lattice-best-path`, `lattice-compose`, `lattice-depth-per-frame`, `lattice-determinize`, `lattice-determinize-pruned`, `lattice-lmrescore`, `lattice-lmrescore-const-arpa`, `lattice-oracle`, `lattice-prune`, `lattice-scale`, `lattice-to-phone-lattice`, `lattice-to-post`, `linear-to-nbest`, `make-h-transducer`, `matrix-dim`, `matrix-sum`, `nbest-to-ctm`, `nbest-to-prons`, `nnet-get-feature-transform`, `nnet3-am-adjust-priors`, `nnet3-am-copy`, `nnet3-am-info`, `nnet3-am-init`, `nnet3-average`, `nnet3-chain-acc-lda-stats`, `nnet3-chain-combine2`, `nnet3-chain-copy-egs`, `nnet3-chain-get-egs`, `nnet3-chain-merge-egs`, `nnet3-chain-shuffle-egs`, `nnet3-chain-train`, `nnet3-chain-train2`, `nnet3-compute`, `nnet3-copy`, `nnet3-info`, `nnet3-init`, `nnet3-latgen-faster`, `nnet3-latgen-faster-parallel`, `nnet3-show-progress`, `paste-feats`, `post-to-pdf-post`, `post-to-phone-post`, `post-to-weights`, `process-kaldi-pitch-feats`, `scale-post`, `select-feats`, `shift-feats`, `splice-feats`, `subsample-feats`, `subset-feats`, `sum-lda-accs`, `sum-post`, `sum-tree-stats`, `transform-feats`, `tree-info`, `vector-scale`, `vector-sum`, `weight-post`, `weight-silence-post`

## Other wheel commands

`fstarcsort`, `fstcompile`, `fstcompose`, `fstconvert`, `fstinfo`, `fstprint`, `fstproject`, `fstrandgen`, `fstrmepsilon`, `fsttopsort`, `kaldi-rust-align-transcripts`, `kaldi-rust-codeswitch-align`, `kaldi-rust-mfa-align`, `kaldi-rust-mfa-corpus-align`, `kaldi-rust-mfa-runtime`, `kaldi-rust-multilingual-align`, `kaldi-rust-train-chain`, `kaldi-rust-train-chain-egs`, `rust-mfa`
