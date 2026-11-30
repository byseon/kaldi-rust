// C++ reference executable used only by tools/check_chain_objective.py.
#include "chain/chain-denominator.h"
#include "chain/chain-numerator.h"
#include "nnet3/nnet-chain-example.h"

#include <cmath>
#include <iomanip>
#include <iostream>
#include <memory>

using kaldi::BaseFloat;
using kaldi::CuMatrix;
using kaldi::Matrix;

static void WriteMatrix(const Matrix<BaseFloat> &matrix) {
  for (int r = 0; r < matrix.NumRows(); ++r)
    for (int c = 0; c < matrix.NumCols(); ++c)
      std::cout << matrix(r, c) << ' ';
  std::cout << '\n';
}

int main(int argc, char **argv) {
  if (argc != 6) return 2;
  std::unique_ptr<fst::StdVectorFst> fst(fst::StdVectorFst::Read(argv[1]));
  if (!fst) return 1;
  kaldi::nnet3::SequentialNnetChainExampleReader reader(std::string("ark:") + argv[2]);
  const int index = std::stoi(argv[3]);
  for (int i = 0; i < index && !reader.Done(); ++i) reader.Next();
  if (reader.Done()) return 1;
  auto &eg = reader.Value();
  auto sup = eg.outputs.at(0).supervision;
  if (eg.inputs.size() != 1 || eg.outputs.size() != 1 || sup.num_sequences != 1) return 1;
  // MergeSupervision applies these operations after concatenating examples.
  if (!(sup.fst.Properties(fst::kNoEpsilons, true) & fst::kNoEpsilons)) {
    fst::RmEpsilon(&sup.fst);
    kaldi::chain::SortBreadthFirstSearch(&sup.fst);
  }
  kaldi::chain::ChainTrainingOptions opts;
  opts.leaky_hmm_coefficient = std::stof(argv[4]);
  const double amplitude = std::stod(argv[5]);
  Matrix<BaseFloat> scores(sup.frames_per_sequence, sup.label_dim);
  for (int t = 0; t < scores.NumRows(); ++t)
    for (int p = 0; p < scores.NumCols(); ++p)
      scores(t, p) = amplitude * std::sin(0.34 * t + 0.071 * p);
  CuMatrix<BaseFloat> logits(scores), post(scores.NumRows(), scores.NumCols());
  std::cout << std::setprecision(17) << reader.Key() << '\n';
  Matrix<BaseFloat> features;
  eg.inputs[0].features.GetMatrix(&features);
  WriteMatrix(features);
  const int first_time = eg.inputs[0].indexes.front().t;
  for (const auto &i : eg.outputs[0].indexes) std::cout << i.t - first_time << ' ';
  std::cout << '\n';
  for (int t = 0; t < eg.outputs[0].deriv_weights.Dim(); ++t)
    std::cout << eg.outputs[0].deriv_weights(t) << ' ';
  std::cout << '\n' << sup.weight << '\n';
  WriteMatrix(scores);
  kaldi::chain::DenominatorGraph graph(*fst, sup.label_dim);
  kaldi::chain::DenominatorComputation den(opts, graph, 1, logits);
  std::cout << den.Forward() << '\n';
  if (!den.Backward(1.0, &post)) return 1;
  WriteMatrix(Matrix<BaseFloat>(post));
  kaldi::chain::NumeratorComputation num(sup, logits);
  std::cout << num.Forward() << '\n';
  post.SetZero();
  num.Backward(&post);
  WriteMatrix(Matrix<BaseFloat>(post));
}
