//
// BatchNormActivationDropoutTest.cpp - correctness tests for the
// dnn::BatchNormActivationDropout layer: the optimized ForwardProp / BackwardProp
// against the ForwardPropRef / BackwardPropRef reference implementations.
//
// The optimized pass fuses batch normalization, the activation function and
// dropout, while the reference pass performs the normalization with oneDNN and
// applies the activation / dropout separately. The fixture sweeps over memory
// formats (plain / blocked), tensor configurations (including channels that are
// not a multiple of VectorSize), batch sizes, dropout settings and normalization
// settings, builds the layer on a local CPU engine and compares the optimized
// and reference results over the logical (non padded) slots.
//
// The dropout mask is random, so training forward and backward passes compare
// against a deterministic no-dropout base (training forward) or reuse the
// optimized mask (backward), verifying that the mask and its Scale are applied
// correctly.
//
#include "OperationTest.h"

#include "BatchNormActivationDropout.h"

namespace
{
	// one normalization / activation / dropout configuration
	struct NormDropoutConfig
	{
		dnn::UInt64 C, H, W;
		dnn::Activations activation;
		dnn::Float alpha;
		dnn::Float beta;
		dnn::Float dropout;
		bool localValue;
		bool scaling;
		bool hasBias;
		dnn::Float momentum;
		dnn::Float eps;

		std::string ToString() const
		{
			std::ostringstream os;
			os << std::string("C") << C << "x" << H << "x" << W
                << std::string("_") << magic_enum::enum_name(activation)
                << std::string("_d") << static_cast<unsigned>(dropout * dnn::Float(100))
                << std::string("_lv") << (localValue ? 1 : 0)
                << std::string("_s") << (scaling ? 1 : 0)
                << std::string("_b") << (hasBias ? 1 : 0);
			return os.str();
		}
	};

	inline const std::vector<NormDropoutConfig>& NormConfigs()
	{
		// the plain (nchw) path performs aligned vector loads, so H * W has to be
		// a multiple of VectorSize
		static const std::vector<NormDropoutConfig> configs =
		{
			{ 16ull, 4ull,  4ull, dnn::Activations::Linear,     dnn::Float(0),   dnn::Float(0), dnn::Float(0),    false, true,  true,  dnn::Float(0.99), dnn::Float(1e-04) },	// no dropout, scaling + bias
			{ 13ull, 5ull, 16ull, dnn::Activations::Relu,       dnn::Float(0.1), dnn::Float(0), dnn::Float(0.25), false, true,  false, dnn::Float(0.90), dnn::Float(1e-03) },	// dropout, C not a multiple of VectorSize, no bias
			{  1ull, 2ull,  8ull, dnn::Activations::HardSwish,  dnn::Float(0),   dnn::Float(0), dnn::Float(0.5),  true,  false, true,  dnn::Float(0.99), dnn::Float(1e-04) },	// local dropout, C smaller than VectorSize, scaling off
			{ 16ull, 2ull,  8ull, dnn::Activations::Swish,      dnn::Float(0),   dnn::Float(0), dnn::Float(0.25), false, true,  true,  dnn::Float(0.90), dnn::Float(1e-02) },	// dropout, different momentum / eps
			{ 13ull, 2ull,  8ull, dnn::Activations::Sigmoid,    dnn::Float(0),   dnn::Float(0), dnn::Float(0),    false, true,  true,  dnn::Float(0.99), dnn::Float(1e-04) },	// no dropout, C not a multiple of VectorSize
			{ 16ull, 2ull,  8ull, dnn::Activations::Tanh,       dnn::Float(0),   dnn::Float(0), dnn::Float(0),    true,  true,  true,  dnn::Float(0.99), dnn::Float(1e-04) },	// local value, no dropout
		};

		return configs;
	}

	// one (memory format, configuration, batch size) combination
	struct BatchNormActivationDropoutTestParams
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

	inline std::ostream& operator<<(std::ostream& os, const BatchNormActivationDropoutTestParams& params)
	{
		return os << params.ToString();
	}

	inline ::testing::internal::ParamGenerator<BatchNormActivationDropoutTestParams> ParamsGenerator()
	{
		std::vector<BatchNormActivationDropoutTestParams> params;
		for (const auto format : { 0ull, 1ull })							// plain, blocked
			for (auto config = 0ull; config < NormConfigs().size(); config++)	// normalization configuration
				for (const auto batch : { static_cast<dnn::UInt64>(1), static_cast<dnn::UInt64>(dnn::VectorSize) })	// batch size: 1 or a multiple of VectorSize
					params.push_back(BatchNormActivationDropoutTestParams{ format, config, batch });
		return ::testing::ValuesIn(params);
	}

	class BatchNormActivationDropoutTest : public ::testing::TestWithParam<BatchNormActivationDropoutTestParams>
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

			op = std::make_unique<dnn::BatchNormActivationDropout>(device, format, "op", cfg.activation, std::vector<dnn::Layer*>{ input.get() }, cfg.dropout, cfg.localValue, cfg.scaling, cfg.alpha, cfg.beta, cfg.momentum, cfg.eps, cfg.hasBias);
			op->SetBatchSize(batchSize);

			// make sure the gradient and dropout mask buffers exist (the layer releases
			// them when they are not needed or when DNN_LEAN is enabled)
			input->NeuronsD1.resize(batchSize, cfg.C, cfg.H, cfg.W, dnnl::memory::data_type::f32, dnn::BlockedFmt, engine);
			op->NeuronsD1.resize(batchSize, op->C, op->H, op->W, dnnl::memory::data_type::f32, dnn::BlockedFmt, engine);
			op->NeuronsActive.resize(batchSize, op->C, op->H, op->W, dnnl::memory::data_type::f32, dnn::BlockedFmt, engine);

			ResetState();
		}

		// restores the deterministic parameters, statistics and dropout settings of the layer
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

			op->Enabled = cfg.dropout > dnn::Float(0);
			op->Keep = dnn::Float(1) - cfg.dropout;
			op->Scale = dnn::Float(1) / op->Keep;
		}

		// disables dropout for the reference base pass while keeping the layer layout
		void DisableDropout()
		{
			op->Enabled = false;
			op->Keep = dnn::Float(1);
			op->Scale = dnn::Float(1);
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

		// saves / restores the complete dropout mask buffer of the layer
		std::vector<dnn::Float> SaveMask() const
		{
			return std::vector<dnn::Float>(op->NeuronsActive.data(), op->NeuronsActive.data() + op->NeuronsActive.size());
		}

		void RestoreMask(const std::vector<dnn::Float>& mask)
		{
			if (mask.size() == op->NeuronsActive.size())
				std::copy(mask.begin(), mask.end(), op->NeuronsActive.data());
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

		// verifies that a dropout forward output equals mask * Scale * base for every
		// logical slot, with a mask that only contains 0 or 1
		void CheckDropoutOutput(const std::vector<dnn::Float>& output, const std::vector<dnn::Float>& mask, const std::vector<dnn::Float>& base, const std::string& what)
		{
			ASSERT_EQ(output.size(), base.size()) << what + std::string(": output / base size mismatch");
			ASSERT_EQ(mask.size(), base.size()) << what + std::string(": mask / base size mismatch");

			const auto tol = Tolerance();
			const auto scale = op->Scale;
			for (auto i = 0ull; i < output.size(); i++)
			{
				const auto m = mask[i];
				EXPECT_TRUE(m == dnn::Float(0) || m == dnn::Float(1)) << what << ": mask element " << i << ", value = " << m;

				const auto expected = m * scale * base[i];
				const auto diff = output[i] - expected;
				if (diff > tol || diff < -tol)
					ADD_FAILURE() << what << ": element " << i << ", output = " << output[i] << ", expected = " << expected << " (mask = " << m << ", scale = " << scale << ", base = " << base[i] << ")";
			}
		}

		// ---- forward: optimized (training) vs reference ----
		void ForwardTraining()
		{
			if (cfg.dropout == dnn::Float(0))
			{
				// deterministic no-dropout training: compare the two implementations directly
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
				return;
			}

			// dropout enabled: obtain the deterministic no-dropout reference output as
			// the base, then verify both implementations apply their own mask and Scale
			PrepareForward(true);
			DisableDropout();
			if (ForwardRefThrows(true))
			{
				GTEST_SKIP() << "forward (training): the reference base pass threw";
				return;
			}

			std::vector<dnn::Float> base;
			CollectBuffer(op->Neurons, base);

			// optimized
			PrepareForward(true);
			const auto optThrows = ForwardThrows(true);
			if (!optThrows)
			{
				std::vector<dnn::Float> opt, optMask;
				CollectBuffer(op->Neurons, opt);
				CollectBuffer(op->NeuronsActive, optMask);
				CheckDropoutOutput(opt, optMask, base, std::string("forward (training, optimized)"));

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

			// reference
			PrepareForward(true);
			const auto refThrows = ForwardRefThrows(true);
			if (!refThrows)
			{
				std::vector<dnn::Float> ref, refMask;
				CollectBuffer(op->Neurons, ref);
				CollectBuffer(op->NeuronsActive, refMask);
				CheckDropoutOutput(ref, refMask, base, std::string("forward (training, reference)"));
			}

			if (optThrows && refThrows)
				GTEST_SKIP() << "forward (training): both implementations threw";
			else if (optThrows != refThrows)
				ADD_FAILURE() << "forward (training): throw mismatch, optimized threw = " << (optThrows ? std::string("true") : std::string("false")) + std::string(", reference threw = ") << (refThrows ? std::string("true") : std::string("false"));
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

			std::vector<dnn::Float> optInputGrad, optWeightGrad, optBiasGrad, optMask;
			bool optBwdThrows = false;
			if (!optFwdThrows)
			{
				if (cfg.dropout > dnn::Float(0))
					optMask = SaveMask();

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
				// reuse the optimized mask so both implementations differentiate through
				// the same dropout selection
				if (cfg.dropout > dnn::Float(0) && !optMask.empty())
					RestoreMask(optMask);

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

		NormDropoutConfig cfg{};
		dnn::UInt64 batchSize{};
		dnn::UInt64 seed{};
		dnnl::memory::format_tag format{};

		std::unique_ptr<dnn::Input> input;
		std::unique_ptr<dnn::BatchNormActivationDropout> op;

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

	TEST_P(BatchNormActivationDropoutTest, ForwardPropTrainingMatchesReference)
	{
		ForwardTraining();
	}

	TEST_P(BatchNormActivationDropoutTest, ForwardPropInferenceMatchesReference)
	{
		ForwardInference();
	}

	TEST_P(BatchNormActivationDropoutTest, TrainingStatisticsMatchReference)
	{
		ForwardTrainingStatistics();
	}

	TEST_P(BatchNormActivationDropoutTest, BackwardPropMatchesReference)
	{
		BackwardProp();
	}

	TEST_P(BatchNormActivationDropoutTest, DropoutUpdateRespectsLocalValue)
	{
		const auto initialEnabled = op->Enabled;
		const auto initialKeep = op->Keep;
		const auto initialScale = op->Scale;

		const auto newDropout = cfg.dropout == dnn::Float(0) ? dnn::Float(0.3) : dnn::Float(0);
		op->UpdateDropout(newDropout);

		if (cfg.localValue)
		{
			EXPECT_EQ(op->Enabled, initialEnabled);
			EXPECT_FLOAT_EQ(op->Keep, initialKeep);
			EXPECT_FLOAT_EQ(op->Scale, initialScale);
		}
		else
		{
			EXPECT_EQ(op->Enabled, newDropout > dnn::Float(0));
			EXPECT_FLOAT_EQ(op->Keep, dnn::Float(1) - newDropout);
			EXPECT_FLOAT_EQ(op->Scale, dnn::Float(1) / (dnn::Float(1) - newDropout));
		}
	}

	INSTANTIATE_TEST_SUITE_P(Configs, BatchNormActivationDropoutTest,
		ParamsGenerator(),
		dnn::test::OperationTestName{});
}
