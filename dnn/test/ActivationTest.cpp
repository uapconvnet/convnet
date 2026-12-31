//
// ActivationTest.cpp - correctness tests for the dnn::Activation layer and the
// activation functions it is built from.
//
// The layer test compares ForwardProp / BackwardProp against reference formulas
// over every supported activation, memory format (plain / blocked), tensor
// configuration (including channels that are not a multiple of VectorSize) and
// batch size. Activations with a oneDNN implementation are checked against the
// scalar formulas (and the custom vectorized path is checked against the scalar
// path); activations implemented directly by the layer are checked the same way.
//
// The function test compares the vectorized static activation functions
// (fVec / dfVec) with their scalar counterparts (f / df) for the activations
// that provide them.
//
#include "OperationTest.h"

#include "Activation.h"

#include <cmath>

namespace
{
	// one activation / parameter / tensor configuration
	struct ActivationConfig
	{
		dnn::Activations activation;
		dnn::Float alpha;
		dnn::Float beta;
		dnn::UInt64 C, H, W;

		std::string ToString() const
		{
			std::ostringstream os;
			os << std::string(magic_enum::enum_name(activation))
                << std::string("_C") << C << "x" << H << "x" << W;
			return os.str();
		}
	};

	inline const std::vector<ActivationConfig>& ActivationConfigs()
	{
		// dnnl::algorithm::eltwise_round only supports forward propagation, and
		// Activation::InitializeDescriptors always builds a backward primitive,
		// so it is left out of the layer sweep.
		static const std::vector<ActivationConfig> configs =
		{
			{ dnn::Activations::Abs,          dnn::Float(0),   dnn::Float(0),   16ull, 4ull, 4ull },
			{ dnn::Activations::ASinh,        dnn::Float(0),   dnn::Float(0),   13ull, 5ull, 7ull },
			{ dnn::Activations::BoundedRelu,  dnn::Float(3),   dnn::Float(0),    1ull, 2ull, 8ull },
			{ dnn::Activations::Clip,         dnn::Float(-1),  dnn::Float(1),   16ull, 3ull, 5ull },
			{ dnn::Activations::ClipV2,       dnn::Float(-1),  dnn::Float(1),   13ull, 5ull, 7ull },
			{ dnn::Activations::Elu,          dnn::Float(0.5), dnn::Float(0),   16ull, 4ull, 4ull },
			{ dnn::Activations::Exp,          dnn::Float(0),   dnn::Float(0),    1ull, 2ull, 8ull },
			{ dnn::Activations::GeluErf,      dnn::Float(0),   dnn::Float(0),   13ull, 5ull, 7ull },
			{ dnn::Activations::GeluTanh,     dnn::Float(0),   dnn::Float(0),   16ull, 3ull, 5ull },
			{ dnn::Activations::HardSigmoid,  dnn::Float(0.3), dnn::Float(0.4), 16ull, 4ull, 4ull },
			{ dnn::Activations::HardSwish,    dnn::Float(0.2), dnn::Float(0.4),  1ull, 2ull, 8ull },
			{ dnn::Activations::Linear,       dnn::Float(2),   dnn::Float(0.5), 13ull, 5ull, 7ull },
			{ dnn::Activations::Log,          dnn::Float(0),   dnn::Float(0),   16ull, 3ull, 5ull },
			{ dnn::Activations::LogSigmoid,   dnn::Float(0),   dnn::Float(0),   16ull, 4ull, 4ull },
			{ dnn::Activations::Mish,         dnn::Float(0),   dnn::Float(0),    1ull, 2ull, 8ull },
			{ dnn::Activations::Pow,          dnn::Float(1.5), dnn::Float(2),   13ull, 5ull, 7ull },
			{ dnn::Activations::Relu,         dnn::Float(0.25), dnn::Float(0),  16ull, 3ull, 5ull },
			{ dnn::Activations::Selu,         dnn::Float(0),   dnn::Float(0),   16ull, 4ull, 4ull },
			{ dnn::Activations::Sigmoid,      dnn::Float(0),   dnn::Float(0),    1ull, 2ull, 8ull },
			{ dnn::Activations::SoftPlus,     dnn::Float(0),   dnn::Float(0),   13ull, 5ull, 7ull },
			{ dnn::Activations::SoftRelu,     dnn::Float(2),   dnn::Float(0),   16ull, 3ull, 5ull },
			{ dnn::Activations::SoftSign,     dnn::Float(0),   dnn::Float(0),   16ull, 4ull, 4ull },
			{ dnn::Activations::Sqrt,         dnn::Float(0),   dnn::Float(0),    1ull, 2ull, 8ull },
			{ dnn::Activations::Square,       dnn::Float(0),   dnn::Float(0),   13ull, 5ull, 7ull },
			{ dnn::Activations::Swish,        dnn::Float(2),   dnn::Float(0),   16ull, 3ull, 5ull },
			{ dnn::Activations::Tanh,         dnn::Float(0),   dnn::Float(0),   16ull, 4ull, 4ull },
			{ dnn::Activations::TanhExp,      dnn::Float(0),   dnn::Float(0),    1ull, 2ull, 8ull },
		};

		return configs;
	}

	// deterministic input values in a domain that exercises the activation's
	// piecewise regions (positive for Log / Pow / Sqrt, straddling the bounds for
	// bounded activations, etc.)
	inline dnn::Float ActivationInputValue(const ActivationConfig& cfg, const dnn::UInt64 seed, const dnn::UInt64 n, const dnn::UInt64 c, const dnn::UInt64 h, const dnn::UInt64 w)
	{
		const auto value = dnn::test::TestValue(100000ull + seed, n, c, h, w);

		switch (cfg.activation)
		{
		case dnn::Activations::Log:
		case dnn::Activations::Pow:
		case dnn::Activations::Sqrt:
			// [0.1, 2.0)
			return dnn::Float(0.1) + ((value + dnn::Float(1)) * dnn::Float(0.95));
		case dnn::Activations::BoundedRelu:
			// [-2.0, 5.0), covering 0 and the upper bound 3
			return dnn::Float(1.5) + (value * dnn::Float(3.5));
		case dnn::Activations::HardSigmoid:
		case dnn::Activations::HardSwish:
			// [-4.0, 4.0), covering the piecewise bounds
			return value * dnn::Float(4);
		default:
			// [-2.0, 2.0)
			return value * dnn::Float(2);
		}
	}

	inline dnn::Float ReferenceForward(const dnn::Activation& op, const dnn::Float x)
	{
		switch (op.ActivationFunction)
		{
		case dnn::Activations::Clip:
		case dnn::Activations::ClipV2:
			return std::max(op.Alpha, std::min(op.Beta, x));
		case dnn::Activations::GeluErf:
		{
			const auto v = x * dnn::Float(0.707106769084930419921875);
			return dnn::Float(0.5) * x * (dnn::Float(1) + std::erf(v));
		}
		case dnn::Activations::GeluTanh:
		{
			const auto g = x * dnn::Float(0.79788458347320556640625) * (dnn::Float(1) + dnn::Float(0.044715) * x * x);
			return dnn::Float(0.5) * x * (dnn::Float(1) + std::tanh(g));
		}
		case dnn::Activations::Sqrt:
			return std::sqrt(x);
		case dnn::Activations::Square:
			return x * x;
		default:
			return op.Func.f(x, op.Alpha, op.Beta);
		}
	}

	inline dnn::Float ReferenceDerivative(const dnn::Activation& op, const dnn::Float x)
	{
		switch (op.ActivationFunction)
		{
		case dnn::Activations::Clip:
			return (x > op.Alpha && x <= op.Beta) ? dnn::Float(1) : dnn::Float(0);
		case dnn::Activations::ClipV2:
			return (x > op.Alpha && x < op.Beta) ? dnn::Float(1) : dnn::Float(0);
		case dnn::Activations::GeluErf:
		{
			const auto v = x * dnn::Float(0.707106769084930419921875);
			return dnn::Float(0.5) * (dnn::Float(1) + std::erf(v) + v * dnn::Float(1.12837922573089599609375) * std::exp(-v * v));
		}
		case dnn::Activations::GeluTanh:
		{
			const auto g = x * dnn::Float(0.79788458347320556640625) * (dnn::Float(1) + dnn::Float(0.044715) * x * x);
			const auto dg = dnn::Float(0.79788458347320556640625) * (dnn::Float(1) + dnn::Float(3) * dnn::Float(0.044715) * x * x);
			const auto v = std::tanh(g);
			return dnn::Float(0.5) * (dnn::Float(1) + v) * (dnn::Float(1) + x * (dnn::Float(1) - v) * dg);
		}
		case dnn::Activations::Sqrt:
			return dnn::Float(1) / (dnn::Float(2) * std::sqrt(x));
		case dnn::Activations::Square:
			return dnn::Float(2) * x;
		default:
			return op.Func.df(x, op.Alpha, op.Beta);
		}
	}

	// activations for which GetActivation() provides scalar and vector functions
	inline bool HasActivationFunction(const dnn::Activations activation)
	{
		switch (activation)
		{
		case dnn::Activations::Clip:
		case dnn::Activations::ClipV2:
		case dnn::Activations::GeluErf:
		case dnn::Activations::GeluTanh:
		case dnn::Activations::Round:
		case dnn::Activations::Sqrt:
		case dnn::Activations::Square:
			return false;
		default:
			return true;
		}
	}

	// one (memory format, configuration, batch size) combination
	struct ActivationTestParams
	{
		dnn::UInt64 format;	// 0 = plain (nchw), 1 = blocked (nChw8c/nChw16c)
		dnn::UInt64 config;	// index into ActivationConfigs()
		dnn::UInt64 batch;	// batch size

		std::string ToString() const
		{
			const auto& cfg = ActivationConfigs()[config];
			std::ostringstream os;
			os << (format == 0ull ? std::string("plain") : std::string("blocked"))
                << std::string("_") << cfg.ToString()
                << std::string("_N") << batch;
			return os.str();
		}
	};

	inline std::ostream& operator<<(std::ostream& os, const ActivationTestParams& params)
	{
		return os << params.ToString();
	}

	inline ::testing::internal::ParamGenerator<ActivationTestParams> ParamsGenerator()
	{
		std::vector<ActivationTestParams> params;
		for (const auto format : { 0ull, 1ull })							// plain, blocked
			for (auto config = 0ull; config < ActivationConfigs().size(); config++)	// activation configuration
				for (const auto batch : { static_cast<dnn::UInt64>(1), static_cast<dnn::UInt64>(dnn::VectorSize) })	// batch size
					params.push_back(ActivationTestParams{ format, config, batch });
		return ::testing::ValuesIn(params);
	}

	class ActivationTest : public ::testing::TestWithParam<ActivationTestParams>
	{
	protected:
		void SetUp() override
		{
			const auto& param = GetParam();
			cfg = ActivationConfigs()[param.config];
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

			op = std::make_unique<dnn::Activation>(device, format, "op", cfg.activation, std::vector<dnn::Layer*>{ input.get() }, cfg.alpha, cfg.beta);
			op->SetBatchSize(batchSize);

			// make sure the gradient buffers exist (the layer releases its own
			// gradient buffer when DNN_LEAN is enabled)
			input->NeuronsD1.resize(batchSize, cfg.C, cfg.H, cfg.W, dnnl::memory::data_type::f32, dnn::BlockedFmt, engine);
			op->NeuronsD1.resize(batchSize, op->C, op->H, op->W, dnnl::memory::data_type::f32, dnn::BlockedFmt, engine);
		}

		// fills the input buffer using the layer layout (which matches the input layout)
		void FillInput()
		{
			dnn::test::FillLayerBuffer(*op, input->Neurons, batchSize, [&](const dnn::UInt64 n, const dnn::UInt64 c, const dnn::UInt64 h, const dnn::UInt64 w)
			{
				return ActivationInputValue(cfg, seed, n, c, h, w);
			});
		}

		// prepares a fresh forward pass state: deterministic input values, a sentinel
		// output buffer and, for training, a non-zero output gradient buffer
		void PrepareForward(const bool training)
		{
			FillInput();
			dnn::test::FillSentinel(op->Neurons);
			if (training)
				dnn::test::FillLayerBuffer(*op, op->NeuronsD1, 300000ull + seed, batchSize);
		}

		// prepares the backward state on top of a forward training pass: a deterministic
		// output gradient and a zeroed input gradient (the custom path accumulates into
		// the input gradient while the oneDNN path overwrites it)
		void PrepareBackward()
		{
			dnn::test::FillLayerBuffer(*op, op->NeuronsD1, 400000ull + seed, batchSize);
			dnn::fast_memzero(input->NeuronsD1.data(), input->NeuronsD1.size() * sizeof(dnn::Float));
		}

		std::vector<dnn::Float> ExpectedForward()
		{
			std::vector<dnn::Float> inputs, expected;
			dnn::test::Collect(*op, input->Neurons, batchSize, inputs);
			expected.reserve(inputs.size());
			for (const auto value : inputs)
				expected.push_back(ReferenceForward(*op, value));
			return expected;
		}

		std::vector<dnn::Float> ExpectedBackward()
		{
			std::vector<dnn::Float> inputs, gradient, expected;
			dnn::test::Collect(*op, input->Neurons, batchSize, inputs);
			dnn::test::Collect(*op, op->NeuronsD1, batchSize, gradient);
			expected.reserve(inputs.size());
			for (auto i = 0ull; i < inputs.size(); i++)
				expected.push_back(ReferenceDerivative(*op, inputs[i]) * gradient[i]);
			return expected;
		}

		// ---- forward: optimized (training) vs reference ----
		void ForwardTraining()
		{
			PrepareForward(true);
			op->ForwardProp(batchSize, true);

			std::vector<dnn::Float> opt;
			dnn::test::Collect(*op, op->Neurons, batchSize, opt);

#ifndef DNN_LEAN
			std::vector<dnn::Float> grads;
			dnn::test::Collect(*op, op->NeuronsD1, batchSize, grads);
			auto notZeroed = 0ull;
			for (const auto value : grads)
				if (value != dnn::Float(0))
					notZeroed++;
			EXPECT_EQ(notZeroed, 0ull) << "forward (training): NeuronsD1 not zeroed";
#endif // DNN_LEAN

			dnn::test::ExpectClose(opt, ExpectedForward(), std::string("forward (training)"), Tolerance());
		}

		// ---- forward: optimized (inference) vs reference ----
		void ForwardInference()
		{
			PrepareForward(false);
			op->ForwardProp(batchSize, false);

			std::vector<dnn::Float> opt;
			dnn::test::Collect(*op, op->Neurons, batchSize, opt);

			dnn::test::ExpectClose(opt, ExpectedForward(), std::string("forward (inference)"), Tolerance());
		}

		// ---- backward: optimized vs reference ----
		void BackwardProp()
		{
			PrepareForward(true);
			op->ForwardProp(batchSize, true);

			PrepareBackward();
			const auto expected = ExpectedBackward();
			op->BackwardProp(batchSize);

			std::vector<dnn::Float> opt;
			dnn::test::Collect(*op, input->NeuronsD1, batchSize, opt);

			dnn::test::ExpectClose(opt, expected, std::string("backward"), Tolerance());
		}

		virtual dnn::Float Tolerance() const
		{
			return dnn::Float(1e-3);
		}

		dnnl::engine engine{ dnnl::engine::kind::cpu, 0 };
		dnnl::stream stream{ engine };
		dnn::Device device{ engine, stream };

		ActivationConfig cfg{};
		dnn::UInt64 batchSize{};
		dnn::UInt64 seed{};
		dnnl::memory::format_tag format{};

		std::unique_ptr<dnn::Input> input;
		std::unique_ptr<dnn::Activation> op;
	};

	TEST_P(ActivationTest, ForwardPropTrainingMatchesReference)
	{
		ForwardTraining();
	}

	TEST_P(ActivationTest, ForwardPropInferenceMatchesReference)
	{
		ForwardInference();
	}

	TEST_P(ActivationTest, BackwardPropMatchesReference)
	{
		BackwardProp();
	}

	INSTANTIATE_TEST_SUITE_P(Configs, ActivationTest,
		ParamsGenerator(),
		dnn::test::OperationTestName{});

	// ---- vectorized vs scalar static activation functions ----
	struct ActivationFunctionTestParams
	{
		dnn::UInt64 config;	// index into ActivationConfigs()

		std::string ToString() const
		{
			return ActivationConfigs()[config].ToString();
		}
	};

	inline std::ostream& operator<<(std::ostream& os, const ActivationFunctionTestParams& params)
	{
		return os << params.ToString();
	}

	inline ::testing::internal::ParamGenerator<ActivationFunctionTestParams> FunctionParamsGenerator()
	{
		std::vector<ActivationFunctionTestParams> params;
		for (auto config = 0ull; config < ActivationConfigs().size(); config++)
			if (HasActivationFunction(ActivationConfigs()[config].activation))
				params.push_back(ActivationFunctionTestParams{ config });
		return ::testing::ValuesIn(params);
	}

	class ActivationFunctionTest : public ::testing::TestWithParam<ActivationFunctionTestParams>
	{
	protected:
		void SetUp() override
		{
			cfg = ActivationConfigs()[GetParam().config];
			act = dnn::Activation::GetActivation(cfg.activation);
			alpha = dnn::Activation::GetAlpha(cfg.activation, cfg.alpha, cfg.beta);
			beta = dnn::Activation::GetBeta(cfg.activation, cfg.alpha, cfg.beta);
			seed = static_cast<dnn::UInt64>(GetParam().config) * 2ull + 1ull;
		}

		ActivationConfig cfg{};
		dnn::Act act{};
		dnn::Float alpha{};
		dnn::Float beta{};
		dnn::UInt64 seed{};
	};

	TEST_P(ActivationFunctionTest, VectorFunctionsMatchScalar)
	{
		const auto size = dnn::VectorSize * 64ull;
		dnn::FloatVector values(size);
		for (auto i = 0ull; i < size; i++)
			values[i] = ActivationInputValue(cfg, seed, 0ull, i, 0ull, 0ull);

		const auto tol = dnn::Float(1e-4);
		for (auto i = 0ull; i < size; i += dnn::VectorSize)
		{
			alignas(64) dnn::Float fv[dnn::VectorSize];
			alignas(64) dnn::Float dfv[dnn::VectorSize];
			const auto x = dnn::VecFloat().load_a(&values[i]);
			act.fVec(x, alpha, beta).store_a(fv);
			act.dfVec(x, alpha, beta).store_a(dfv);

			for (auto k = 0ull; k < dnn::VectorSize; k++)
			{
				const auto input = values[i + k];
				const auto expectedF = act.f(input, alpha, beta);
				const auto expectedDf = act.df(input, alpha, beta);
				const auto diffF = fv[k] - expectedF;
				const auto diffDf = dfv[k] - expectedDf;
				if (diffF > tol || diffF < -tol)
					ADD_FAILURE() << cfg.ToString() << ": fVec element " << (i + k) << ", input = " << input << ", vector = " << fv[k] << ", scalar = " << expectedF;
				if (diffDf > tol || diffDf < -tol)
					ADD_FAILURE() << cfg.ToString() << ": dfVec element " << (i + k) << ", input = " << input << ", vector = " << dfv[k] << ", scalar = " << expectedDf;
			}
		}
	}

	INSTANTIATE_TEST_SUITE_P(Configs, ActivationFunctionTest,
		FunctionParamsGenerator(),
		dnn::test::OperationTestName{});
}
