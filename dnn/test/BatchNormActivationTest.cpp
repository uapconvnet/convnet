//
// BatchNormActivationTest.cpp - correctness tests for the dnn::BatchNormActivation
// layer: the optimized ForwardProp / BackwardProp against the ForwardPropRef /
// BackwardPropRef reference implementations.
//
// The optimized pass fuses batch normalization and the activation function, while
// the reference pass performs the normalization with oneDNN and applies the
// activation separately. The fixture sweeps over memory formats (plain / blocked),
// tensor configurations (including channels that are not a multiple of
// VectorSize), batch sizes and normalization / activation settings, builds the
// layer on a local CPU engine and compares the optimized and reference results
// over the logical (non padded) slots.
//
#include "OperationTest.h"

#include "BatchNormActivation.h"

namespace
{
	// one normalization / activation configuration
	struct NormConfig
	{
		dnn::UInt64 C, H, W;
		dnn::Activations activation;
		dnn::Float alpha;
		dnn::Float beta;
		bool scaling;
		bool hasBias;
		dnn::Float momentum;
		dnn::Float eps;

		std::string ToString() const
		{
			std::ostringstream os;
			os << std::string("C") << C << "x" << H << "x" << W
                << std::string("_") << magic_enum::enum_name(activation)
                << std::string("_s") << (scaling ? 1 : 0)
                << std::string("_b") << (hasBias ? 1 : 0);
			return os.str();
		}
	};

	inline const std::vector<NormConfig>& NormConfigs()
	{
		// the plain (nchw) path performs aligned vector loads, so H * W has to be
		// a multiple of VectorSize
		static const std::vector<NormConfig> configs =
		{
			{ 16ull, 4ull,  4ull, dnn::Activations::Linear,     dnn::Float(0),   dnn::Float(0),   true,  true,  dnn::Float(0.99), dnn::Float(1e-04) },	// baseline, scaling + bias
			{ 13ull, 5ull, 16ull, dnn::Activations::Relu,       dnn::Float(0.1), dnn::Float(0),   true,  false, dnn::Float(0.90), dnn::Float(1e-03) },	// C not a multiple of VectorSize, no bias
			{  1ull, 2ull,  8ull, dnn::Activations::HardSwish,  dnn::Float(0),   dnn::Float(0),   false, true,  dnn::Float(0.99), dnn::Float(1e-04) },	// C smaller than VectorSize, scaling off
			{ 16ull, 2ull,  8ull, dnn::Activations::Swish,      dnn::Float(0),   dnn::Float(0),   true,  true,  dnn::Float(0.90), dnn::Float(1e-02) },	// different momentum / eps
			{ 13ull, 2ull,  8ull, dnn::Activations::Sigmoid,    dnn::Float(0),   dnn::Float(0),   true,  true,  dnn::Float(0.99), dnn::Float(1e-04) },	// C not a multiple of VectorSize
		};

		return configs;
	}

	// one (memory format, configuration, batch size) combination
	struct BatchNormActivationTestParams
	{
		dnn::UInt64 format;	// 0 = plain (nchw), 1 = blocked (nChw8c/nChw16c)
		dnn::UInt64 config;	// index into NormConfigs()
		dnn::UInt64 batch;	// batch size

		std::string ToString() const
		{
			const auto& cfg = NormConfigs()[config];
			std::ostringstream os;
			os << (format == 0ull ? std::string("plain") : std::string("blocked"))
                << std::string("_") << cfg.ToString()
                << std::string("_N") << batch;
			return os.str();
		}
	};

	inline std::ostream& operator<<(std::ostream& os, const BatchNormActivationTestParams& params)
	{
		return os << params.ToString();
	}

	inline ::testing::internal::ParamGenerator<BatchNormActivationTestParams> ParamsGenerator()
	{
		std::vector<BatchNormActivationTestParams> params;
		for (const auto format : { 0ull, 1ull })							// plain, blocked
			for (auto config = 0ull; config < NormConfigs().size(); config++)	// normalization configuration
				for (const auto batch : { static_cast<dnn::UInt64>(1), static_cast<dnn::UInt64>(dnn::VectorSize) })	// batch size: 1 or a multiple of VectorSize
					params.push_back(BatchNormActivationTestParams{ format, config, batch });
		return ::testing::ValuesIn(params);
	}

	class BatchNormActivationTest : public ::testing::TestWithParam<BatchNormActivationTestParams>
	{
	protected:
		void SetUp() override
		{
			const auto& param = GetParam();
			cfg = NormConfigs()[param.config];
			batchSize = param.batch;
			format = param.format == 0ull ? dnn::PlainFmt : dnnl::memory::format_tag::any;
			seed = (param.format * 8ull + param.config) * 2ull + (batchSize == 1ull ? 0ull : 1ull);

			input = std::make_unique<dnn::Input>(device, format, "input", cfg.C, 1ull, cfg.H, cfg.W);
			input->SetBatchSize(batchSize);

			// blocked input: expose the blocked layout through the input descriptors so
			// that the layer picks the blocked format and the reference reads the same layout
			if (param.format == 1ull)
			{
				input->DstMemDesc = std::make_unique<dnnl::memory::desc>(dnnl::memory::desc(dnnl::memory::dims({ dnnl::memory::dim(batchSize), dnnl::memory::dim(cfg.C), dnnl::memory::dim(cfg.H), dnnl::memory::dim(cfg.W) }), dnnl::memory::data_type::f32, dnn::BlockedFmt));
				input->DiffDstMemDesc = std::make_unique<dnnl::memory::desc>(*input->DstMemDesc);
			}

			op = std::make_unique<dnn::BatchNormActivation>(device, format, "op", cfg.activation, std::vector<dnn::Layer*>{ input.get() }, cfg.scaling, cfg.alpha, cfg.beta, cfg.momentum, cfg.eps, cfg.hasBias);
			op->SetBatchSize(batchSize);

			// make sure the gradient buffers exist (the layer releases its own
			// gradient buffer when DNN_LEAN is enabled)
			input->NeuronsD1.resize(batchSize, cfg.C, cfg.H, cfg.W, dnnl::memory::data_type::f32, dnn::BlockedFmt, engine);
			op->NeuronsD1.resize(batchSize, op->C, op->H, op->W, dnnl::memory::data_type::f32, dnn::BlockedFmt, engine);

			ResetState();
		}

		// restores the deterministic parameters and statistics of the layer
		void ResetState()
		{
			const auto paddedC = op->PaddedC;

			op->Weights.resize(paddedC);
			op->Biases.resize(paddedC);
			op->RunningMean.resize(paddedC);
			op->RunningVariance.resize(paddedC);
			op->Mean.resize(paddedC);
			op->Variance.resize(paddedC);
			op->InvStdDev.resize(paddedC);
			op->WeightsD1.resize(paddedC);
			op->BiasesD1.resize(paddedC);

			const auto zero = [](dnn::FloatVector& v)
			{
				std::fill(v.begin(), v.end(), dnn::Float(0));
			};

			zero(op->Weights);
			zero(op->Biases);
			zero(op->RunningMean);
			zero(op->RunningVariance);
			zero(op->Mean);
			zero(op->Variance);
			zero(op->InvStdDev);
			zero(op->WeightsD1);
			zero(op->BiasesD1);

			for (auto c = 0ull; c < op->C; c++)
			{
				op->Weights[c] = dnn::Float(1) + (dnn::Float(0.25) * dnn::test::TestValue(1000ull + seed, 0ull, c, 0ull, 0ull));
				op->Biases[c] = (cfg.scaling && cfg.hasBias) ? (dnn::Float(0.25) * dnn::test::TestValue(2000ull + seed, 0ull, c, 0ull, 0ull)) : dnn::Float(0);
				op->RunningMean[c] = dnn::Float(0.5) * dnn::test::TestValue(3000ull + seed, 0ull, c, 0ull, 0ull);
				op->RunningVariance[c] = dnn::Float(0.5) + ((dnn::test::TestValue(4000ull + seed, 0ull, c, 0ull, 0ull) + dnn::Float(1)) * dnn::Float(0.5));
			}
		}

		// fills a layer-shaped buffer using the layer layout (which matches the input layout)
		void FillBuffer(dnn::FloatArray& buffer, const dnn::UInt64 valueSeed)
		{
			dnn::test::FillLayerBuffer(*op, buffer, valueSeed, batchSize);
		}

		// collects the logical slots of a layer-shaped buffer in (n, c, h, w) order
		void CollectBuffer(const dnn::FloatArray& buffer, std::vector<dnn::Float>& values)
		{
			dnn::test::Collect(*op, buffer, batchSize, values);
		}

		void CollectChannels(const dnn::FloatVector& source, std::vector<dnn::Float>& values)
		{
			for (auto c = 0ull; c < op->C; c++)
				values.push_back(source[c]);
		}

		// prepares a fresh forward pass state: deterministic parameters and statistics,
		// deterministic input values and, for training, a non-zero output gradient buffer
		void PrepareForward(const bool training)
		{
			ResetState();
			FillBuffer(input->Neurons, 100000ull + seed);
			dnn::test::FillSentinel(op->Neurons);
			if (training)
				FillBuffer(op->NeuronsD1, 300000ull + seed);
		}

		// prepares the backward state on top of a forward training pass
		void PrepareBackward()
		{
			FillBuffer(op->NeuronsD1, 400000ull + seed);
			// the optimized pass accumulates into the input gradient, while the
			// oneDNN reference overwrites it: start from zero so both compute the
			// same contribution
			dnn::fast_memzero(input->NeuronsD1.data(), input->NeuronsD1.size() * sizeof(dnn::Float));
			std::fill(op->WeightsD1.begin(), op->WeightsD1.end(), dnn::Float(0));
			std::fill(op->BiasesD1.begin(), op->BiasesD1.end(), dnn::Float(0));
		}

		// ---- forward: optimized (training) vs reference ----
		void ForwardTraining()
		{
			PrepareForward(true);
			const auto optThrows = ForwardThrows(true);

			std::vector<dnn::Float> opt;
			if (!optThrows)
			{
				CollectBuffer(op->Neurons, opt);

#ifndef DNN_LEAN
				std::vector<dnn::Float> grads;
				CollectBuffer(op->NeuronsD1, grads);
				auto notZeroed = 0ull;
				for (const auto v : grads)
					if (v != dnn::Float(0))
						notZeroed++;
				EXPECT_EQ(notZeroed, 0ull) << "forward (training): NeuronsD1 not zeroed";
#endif // DNN_LEAN
			}

			PrepareForward(true);
			const auto refThrows = ForwardRefThrows(true);

			std::vector<dnn::Float> ref;
			if (!refThrows)
				CollectBuffer(op->Neurons, ref);

			if (optThrows && refThrows)
				GTEST_SKIP() << "forward (training): both implementations threw";
			else if (optThrows != refThrows)
				ADD_FAILURE() << "forward (training): throw mismatch, optimized threw = " << (optThrows ? std::string("true") : std::string("false")) + std::string(", reference threw = ") << (refThrows ? std::string("true") : std::string("false"));
			else
				dnn::test::ExpectClose(opt, ref, std::string("forward (training)"), Tolerance());
		}

		// ---- forward: optimized (inference) vs reference ----
		void ForwardInference()
		{
			PrepareForward(false);
			const auto optThrows = ForwardThrows(false);

			std::vector<dnn::Float> opt;
			if (!optThrows)
				CollectBuffer(op->Neurons, opt);

			PrepareForward(false);
			const auto refThrows = ForwardRefThrows(false);

			std::vector<dnn::Float> ref;
			if (!refThrows)
				CollectBuffer(op->Neurons, ref);

			if (optThrows && refThrows)
				GTEST_SKIP() << "forward (inference): both implementations threw";
			else if (optThrows != refThrows)
				ADD_FAILURE() << "forward (inference): throw mismatch, optimized threw = " << (optThrows ? std::string("true") : std::string("false")) + std::string(", reference threw = ") << (refThrows ? std::string("true") : std::string("false"));
			else
				dnn::test::ExpectClose(opt, ref, std::string("forward (inference)"), Tolerance());
		}

		// ---- training statistics: optimized vs reference ----
		void ForwardTrainingStatistics()
		{
			PrepareForward(true);
			const auto optThrows = ForwardThrows(true);

			std::vector<dnn::Float> optMean, optVariance, optInvStdDev, optRunningMean, optRunningVariance;
			if (!optThrows)
			{
				CollectChannels(op->Mean, optMean);
				CollectChannels(op->Variance, optVariance);
				CollectChannels(op->InvStdDev, optInvStdDev);
				CollectChannels(op->RunningMean, optRunningMean);
				CollectChannels(op->RunningVariance, optRunningVariance);
			}

			PrepareForward(true);
			const auto refThrows = ForwardRefThrows(true);

			std::vector<dnn::Float> refMean, refVariance, refRunningMean, refRunningVariance;
			if (!refThrows)
			{
				CollectChannels(op->Mean, refMean);
				CollectChannels(op->Variance, refVariance);
				CollectChannels(op->RunningMean, refRunningMean);
				CollectChannels(op->RunningVariance, refRunningVariance);
			}

			if (optThrows && refThrows)
				GTEST_SKIP() << "forward (training statistics): both implementations threw";
			else if (optThrows != refThrows)
				ADD_FAILURE() << "forward (training statistics): throw mismatch, optimized threw = " << (optThrows ? std::string("true") : std::string("false")) + std::string(", reference threw = ") << (refThrows ? std::string("true") : std::string("false"));
			else
			{
				const auto tol = Tolerance();
				dnn::test::ExpectClose(optMean, refMean, std::string("forward (training): Mean"), tol);
				dnn::test::ExpectClose(optVariance, refVariance, std::string("forward (training): Variance"), tol);
				dnn::test::ExpectClose(optRunningMean, refRunningMean, std::string("forward (training): RunningMean"), tol);
				dnn::test::ExpectClose(optRunningVariance, refRunningVariance, std::string("forward (training): RunningVariance"), tol);

				// the reference does not populate InvStdDev; it is the reciprocal
				// square root of the variance used by the optimized pass
				std::vector<dnn::Float> expectedInvStdDev;
				for (const auto v : refVariance)
					expectedInvStdDev.push_back(dnn::Float(1) / std::sqrt(v + op->Eps));
				dnn::test::ExpectClose(optInvStdDev, expectedInvStdDev, std::string("forward (training): InvStdDev"), tol);
			}
		}

		// ---- backward: optimized vs reference ----
		void BackwardProp()
		{
			PrepareForward(true);
			const auto optFwdThrows = ForwardThrows(true);

			std::vector<dnn::Float> optInputGrad, optWeightGrad, optBiasGrad;
			bool optBwdThrows = false;
			if (!optFwdThrows)
			{
				PrepareBackward();
				optBwdThrows = BackwardThrows();
				if (!optBwdThrows)
				{
					CollectBuffer(input->NeuronsD1, optInputGrad);
					CollectChannels(op->WeightsD1, optWeightGrad);
					CollectChannels(op->BiasesD1, optBiasGrad);
				}
			}

			PrepareForward(true);
			const auto refFwdThrows = ForwardRefThrows(true);

			std::vector<dnn::Float> refInputGrad, refWeightGrad, refBiasGrad;
			bool refBwdThrows = false;
			if (!refFwdThrows)
			{
				PrepareBackward();
				refBwdThrows = BackwardRefThrows();
				if (!refBwdThrows)
				{
					CollectBuffer(input->NeuronsD1, refInputGrad);
					CollectChannels(op->WeightsD1, refWeightGrad);
					CollectChannels(op->BiasesD1, refBiasGrad);
				}
			}

			if (optFwdThrows && refFwdThrows)
				GTEST_SKIP() << "backward: both forward implementations threw";
			else if (optFwdThrows != refFwdThrows)
				ADD_FAILURE() << "backward: forward throw mismatch, optimized threw = " << (optFwdThrows ? std::string("true") : std::string("false")) + std::string(", reference threw = ") << (refFwdThrows ? std::string("true") : std::string("false"));
			else if (optBwdThrows && refBwdThrows)
				GTEST_SKIP() << "backward: both implementations threw";
			else if (optBwdThrows != refBwdThrows)
				ADD_FAILURE() << "backward: throw mismatch, optimized threw = " << (optBwdThrows ? std::string("true") : std::string("false")) + std::string(", reference threw = ") << (refBwdThrows ? std::string("true") : std::string("false"));
			else
			{
				const auto tol = Tolerance();
				dnn::test::ExpectClose(optInputGrad, refInputGrad, std::string("backward: input gradients"), tol);
				dnn::test::ExpectClose(optWeightGrad, refWeightGrad, std::string("backward: weight gradients"), tol);
				dnn::test::ExpectClose(optBiasGrad, refBiasGrad, std::string("backward: bias gradients"), tol);
			}
		}

		virtual dnn::Float Tolerance() const
		{
			return dnn::Float(1e-3);
		}

		dnnl::engine engine{ dnnl::engine::kind::cpu, 0 };
		dnnl::stream stream{ engine };
		dnn::Device device{ engine, stream };

		NormConfig cfg{};
		dnn::UInt64 batchSize{};
		dnn::UInt64 seed{};
		dnnl::memory::format_tag format{};

		std::unique_ptr<dnn::Input> input;
		std::unique_ptr<dnn::BatchNormActivation> op;

	private:
		bool ForwardThrows(const bool training)
		{
			try
			{
				op->ForwardProp(batchSize, training);
				return false;
			}
			catch (const std::exception&)
			{
				return true;
			}
		}

		bool ForwardRefThrows(const bool training)
		{
			try
			{
				op->ForwardPropRef(batchSize, training);
				return false;
			}
			catch (const std::exception&)
			{
				return true;
			}
		}

		bool BackwardThrows()
		{
			try
			{
				op->BackwardProp(batchSize);
				return false;
			}
			catch (const std::exception&)
			{
				return true;
			}
		}

		bool BackwardRefThrows()
		{
			try
			{
				op->BackwardPropRef(batchSize);
				return false;
			}
			catch (const std::exception&)
			{
				return true;
			}
		}
	};

	TEST_P(BatchNormActivationTest, ForwardPropTrainingMatchesReference)
	{
		ForwardTraining();
	}

	TEST_P(BatchNormActivationTest, ForwardPropInferenceMatchesReference)
	{
		ForwardInference();
	}

	TEST_P(BatchNormActivationTest, TrainingStatisticsMatchReference)
	{
		ForwardTrainingStatistics();
	}

	TEST_P(BatchNormActivationTest, BackwardPropMatchesReference)
	{
		BackwardProp();
	}

	INSTANTIATE_TEST_SUITE_P(Configs, BatchNormActivationTest,
		ParamsGenerator(),
		dnn::test::OperationTestName{});
}
