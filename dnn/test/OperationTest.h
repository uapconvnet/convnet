#pragma once
//
// OperationTest.h - shared GoogleTest fixture for the correctness tests of the
// Add / Multiply layers.
//
// This is the port of the standalone Test() functions that used to live inside
// Add.h / Multiply.h. For every combination of memory format (plain / blocked),
// broadcast configuration of the second input and batch size, the fixture builds
// its own Input + operation layers on a local CPU engine, runs the optimized
// ForwardProp / BackwardProp against the ForwardPropRef / BackwardPropRef
// reference implementations on identical state and compares the results over the
// logical (non padded) slots.
//
// Every buffer is filled with deterministic pseudo-random values over its logical
// slots. A configuration where only one of the two implementations throws is
// reported as a failure; a configuration where both throw is skipped.
//
#include <algorithm>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

#include <gtest/gtest.h>

#include "Input.h"
#include "Utils.h"

namespace dnn
{
	namespace test
	{
		// broadcast configuration of the second input
		struct BroadcastConfig
		{
			UInt64 C1, H1, W1, C2, H2, W2;
		};

		inline const std::vector<BroadcastConfig>& BroadcastConfigs()
		{
			static const std::vector<BroadcastConfig> configs =
			{
				{ 16ull, 5ull, 7ull, 16ull, 5ull, 7ull },	// equal channels, equal dimensions
				{ 16ull, 5ull, 7ull, 16ull, 1ull, 1ull },	// equal channels, spatial broadcast
				{ 16ull, 5ull, 7ull,  1ull, 5ull, 7ull },	// channel broadcast
				{ 16ull, 1ull, 1ull,  1ull, 1ull, 1ull },	// channel + spatial broadcast (1x1)
				{ 13ull, 5ull, 7ull, 13ull, 5ull, 7ull },	// C not a multiple of VectorSize
				{ 13ull, 5ull, 7ull, 13ull, 1ull, 1ull },	// C not a multiple of VectorSize, spatial broadcast
				{ 13ull, 5ull, 7ull,  1ull, 5ull, 7ull },	// C not a multiple of VectorSize, channel broadcast
				{ 16ull, 5ull, 7ull,  1ull, 1ull, 1ull },	// channel + spatial broadcast (first input larger)
			};

			return configs;
		}

		// drop-path settings for the layers whose inputs carry drop-path semantics
		// (DropPathAdd); every other layer simply ignores them
		struct DropPathConfig
		{
			bool skipFirst = false;
			bool skipSecond = false;
			Float survivalFirst = Float(1);
			Float survivalSecond = Float(1);

			auto Active() const noexcept
			{
				return skipFirst || skipSecond || survivalFirst != Float(1) || survivalSecond != Float(1);
			}

			std::string ToString() const
			{
				std::ostringstream os;
				os << std::string("_skip") << (skipFirst ? 1 : 0) << (skipSecond ? 1 : 0)
                    << std::string("_surv") << survivalFirst << std::string("_") << survivalSecond;
				// a gtest parameter name cannot contain dots
				auto name = os.str();
				std::replace(name.begin(), name.end(), '.', '_');
				return name;
			}
		};

		// one (memory format, broadcast configuration, batch size, drop-path) combination
		struct OperationTestParams
		{
			UInt64 format;	// 0 = plain (nchw), 1 = blocked (nChw8c/nChw16c)
			UInt64 config;	// index into BroadcastConfigs()
			UInt64 batch;	// batch size
			DropPathConfig dropPath;	// applied through ApplyDropPath() by the derived fixtures

			std::string ToString() const
			{
				const auto& cfg = BroadcastConfigs()[config];
				std::ostringstream os;
				os << (format == 0ull ? std::string("plain") : std::string("blocked"))
                    << std::string("_C") << cfg.C1 << "x" << cfg.H1 << "x" << cfg.W1
                    << std::string("_C") << cfg.C2 << "x" << cfg.H2 << "x" << cfg.W2
                    << std::string("_N") << batch;
				if (dropPath.Active())
					os << dropPath.ToString();
				return os.str();
			}
		};

		inline std::ostream& operator<<(std::ostream& os, const OperationTestParams& params)
		{
			return os << params.ToString();
		}

		// name generator: uses OperationTestParams::ToString as the test name suffix
		struct OperationTestName
		{
			template<typename ParamType>
			std::string operator()(const ::testing::TestParamInfo<ParamType>& info) const
			{
				std::ostringstream os;
				os << info.param;
				return os.str();
			}
		};

		// generator sweeping over both memory formats, all broadcast configurations,
		// both batch sizes and the given drop-path configurations
		inline ::testing::internal::ParamGenerator<OperationTestParams> OperationTestParamsGenerator(const std::vector<DropPathConfig>& dropPathConfigs)
		{
			std::vector<OperationTestParams> params;
			for (const auto format : { 0ull, 1ull })								// plain, blocked
				for (auto config = 0ull; config < BroadcastConfigs().size(); config++)	// broadcast configuration
					for (const auto batch : { 1ull, 3ull })							// batch size
						for (const auto& dropPath : dropPathConfigs)
							params.push_back(OperationTestParams{ format, config, batch, dropPath });
			return ::testing::ValuesIn(params);
		}

		// generator without any drop-path configurations
		inline ::testing::internal::ParamGenerator<OperationTestParams> OperationTestParamsGenerator()
		{
			return OperationTestParamsGenerator(std::vector<DropPathConfig>{ DropPathConfig{} });
		}

		// deterministic pseudo-random values in [-1, 1)
		inline UInt64 SplitMix(const UInt64 x) noexcept
		{
			auto z = x + 0x9e3779b97f4a7c15ull;
			z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
			z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
			return z ^ (z >> 31);
		}

		inline Float TestValue(const UInt64 seed, const UInt64 n, const UInt64 c, const UInt64 h, const UInt64 w) noexcept
		{
			const auto x = SplitMix((seed << 32) ^ (n * 0x9e3779b97f4a7c15ull) ^ (c * 0xc2b2ae3d27d4eb4full) ^ (h * 0x165667b19e3779f9ull) ^ w);
			return Float((x >> 11) / 9007199254740992.0) * Float(2.0) - Float(1.0);
		}

		inline void FillSentinel(FloatArray& buffer)
		{
			const auto sentinel = Float(1000000.0);
			for (auto i = 0ull; i < buffer.size(); i++)
				buffer[i] = sentinel;
		}

		// zeroes the padded slots and fills the logical (non padded) slots of a layer buffer
		// with the values produced by the value callable
		template<typename ValueFn>
		inline void FillLayerBuffer(Layer& layer, FloatArray& buffer, const UInt64 batchSize, ValueFn value)
		{
			const auto plain = layer.IsPlainFormat();
			const auto elements = plain ? layer.CDHW() : layer.PaddedCDHW();
			fast_memzero(buffer.data(), elements * batchSize * sizeof(Float));

			for (auto n = 0ull; n < batchSize; n++)
				for (auto c = 0ull; c < layer.C; c++)
					for (auto h = 0ull; h < layer.H; h++)
						for (auto w = 0ull; w < layer.W; w++)
							buffer[plain ? layer.OffsetPlainMem(n, c, h, w) : layer.OffsetPaddedMem(n, c, h, w)] = value(n, c, h, w);
		}

		// same, but the buffer values are the deterministic pseudo-random values
		inline void FillLayerBuffer(Layer& layer, FloatArray& buffer, const UInt64 seed, const UInt64 batchSize)
		{
			FillLayerBuffer(layer, buffer, batchSize, [&](const UInt64 n, const UInt64 c, const UInt64 h, const UInt64 w)
			{
				return TestValue(seed, n, c, h, w);
			});
		}

		// collects the logical (non padded) slots of a layer buffer in (n, c, h, w) order
		inline void Collect(const Layer& layer, const FloatArray& buffer, const UInt64 batchSize, std::vector<Float>& values)
		{
			const auto plain = layer.IsPlainFormat();
			for (auto n = 0ull; n < batchSize; n++)
				for (auto c = 0ull; c < layer.C; c++)
					for (auto h = 0ull; h < layer.H; h++)
						for (auto w = 0ull; w < layer.W; w++)
							values.push_back(buffer[plain ? layer.OffsetPlainMem(n, c, h, w) : layer.OffsetPaddedMem(n, c, h, w)]);
		}

		inline void ExpectClose(const std::vector<Float>& opt, const std::vector<Float>& ref, const std::string& what, const Float tol = Float(1e-3))
		{
			ASSERT_EQ(opt.size(), ref.size()) << what + std::string(": element count mismatch, optimized = ") + std::to_string(opt.size()) + std::string(", reference = ") + std::to_string(ref.size());

			for (auto i = 0ull; i < opt.size(); i++)
			{
				const auto diff = opt[i] - ref[i];
				if (diff > tol || diff < -tol)
					ADD_FAILURE() << what + std::string(": element ") + std::to_string(i) + std::string(", optimized = ") + std::to_string(opt[i]) + std::string(", reference = ") + std::to_string(ref[i]);
			}
		}

		// --------------------------------------------------------------------------------------------
		// Fixture. OpLayer is dnn::Add / dnn::Multiply. RebuildDescriptors must be true for the layers
		// whose forward / backward primitives cache buffers that become stale after the slack resizes
		// done in SetUp() below.
		// --------------------------------------------------------------------------------------------
		template<typename OpLayer, bool RebuildDescriptors>
		class OperationTest : public ::testing::TestWithParam<OperationTestParams>
		{
		protected:
			void SetUp() override
			{
				const auto& param = GetParam();
				cfg = BroadcastConfigs()[param.config];
				batchSize = param.batch;
				format = param.format == 0ull ? PlainFmt : dnnl::memory::format_tag::any;
				seed = (param.format * 8ull + param.config) * 2ull + (batchSize == 1ull ? 0ull : 1ull);

				inFirst = std::make_unique<Input>(device, format, "first", cfg.C1, 1ull, cfg.H1, cfg.W1);
				inSecond = std::make_unique<Input>(device, format, "second", cfg.C2, 1ull, cfg.H2, cfg.W2);

				inFirst->SetBatchSize(batchSize);
				inSecond->SetBatchSize(batchSize);

				if (param.format == 1ull)
				{
					inFirst->DstMemDesc = std::make_unique<dnnl::memory::desc>(dnnl::memory::desc(dnnl::memory::dims({ dnnl::memory::dim(batchSize), dnnl::memory::dim(cfg.C1), dnnl::memory::dim(cfg.H1), dnnl::memory::dim(cfg.W1) }), dnnl::memory::data_type::f32, BlockedFmt));
					inFirst->DiffDstMemDesc = std::make_unique<dnnl::memory::desc>(*inFirst->DstMemDesc);
					inSecond->DstMemDesc = std::make_unique<dnnl::memory::desc>(dnnl::memory::desc(dnnl::memory::dims({ dnnl::memory::dim(batchSize), dnnl::memory::dim(cfg.C2), dnnl::memory::dim(cfg.H2), dnnl::memory::dim(cfg.W2) }), dnnl::memory::data_type::f32, BlockedFmt));
					inSecond->DiffDstMemDesc = std::make_unique<dnnl::memory::desc>(*inSecond->DstMemDesc);
				}

				op = std::make_unique<OpLayer>(device, format, "op", std::vector<Layer*>{ inFirst.get(), inSecond.get() });
				op->SetBatchSize(batchSize);

				// every buffer used by the passes is allocated (no-op when already allocated).
				// VectorSize extra channels are allocated as slack so that stray vectorized
				// tail writes can never corrupt the heap
				inFirst->Neurons.resize(batchSize, cfg.C1 + VectorSize, cfg.H1, cfg.W1, dnnl::memory::data_type::f32, BlockedFmt, engine);
				inFirst->NeuronsD1.resize(batchSize, cfg.C1 + VectorSize, cfg.H1, cfg.W1, dnnl::memory::data_type::f32, BlockedFmt, engine);
				inSecond->Neurons.resize(batchSize, cfg.C2 + VectorSize, cfg.H2, cfg.W2, dnnl::memory::data_type::f32, BlockedFmt, engine);
				inSecond->NeuronsD1.resize(batchSize, cfg.C2 + VectorSize, cfg.H2, cfg.W2, dnnl::memory::data_type::f32, BlockedFmt, engine);
				op->Neurons.resize(batchSize, op->C + VectorSize, op->H, op->W, dnnl::memory::data_type::f32, BlockedFmt, engine);
				op->NeuronsD1.resize(batchSize, op->C + VectorSize, op->H, op->W, dnnl::memory::data_type::f32, BlockedFmt, engine);

				// the slack resizes above reallocated the buffers, so the forward args cached
				// by SetBatchSize point to stale memory - rebuild them
				if (RebuildDescriptors)
					op->InitializeDescriptors(batchSize);

				// drop-path knobs (Skip flags / survival probabilities), a no-op for the
				// layers whose inputs carry no drop-path semantics
				ApplyDropPath();
			}

			// applied at the end of SetUp(); DropPathAddTest overrides it to set the Skip
			// flags and the survival probabilities from the test parameters
			virtual void ApplyDropPath()
			{
			}

			// value generators for the two input buffers, overridable by the derived fixtures
			// (e.g. Divide keeps the divisor of its second input away from zero)
			virtual Float FirstValue(const UInt64 seed, const UInt64 n, const UInt64 c, const UInt64 h, const UInt64 w) const
			{
				return TestValue(seed, n, c, h, w);
			}

			virtual Float SecondValue(const UInt64 seed, const UInt64 n, const UInt64 c, const UInt64 h, const UInt64 w) const
			{
				return TestValue(seed, n, c, h, w);
			}

			virtual Float Tolerance() const
			{
				return Float(1e-3);
			}

			void FillFirstInput(FloatArray& buffer)
			{
				FillLayerBuffer(*inFirst, buffer, batchSize, [&](const UInt64 n, const UInt64 c, const UInt64 h, const UInt64 w)
				{
					return FirstValue(100000ull + seed, n, c, h, w);
				});
			}

			void FillSecondInput(FloatArray& buffer)
			{
				FillLayerBuffer(*inSecond, buffer, batchSize, [&](const UInt64 n, const UInt64 c, const UInt64 h, const UInt64 w)
				{
					return SecondValue(200000ull + seed, n, c, h, w);
				});
			}

			// ---- forward: optimized (training) vs reference ----
			void ForwardTraining()
			{
				FillFirstInput(inFirst->Neurons);
				FillSecondInput(inSecond->Neurons);
				FillSentinel(op->Neurons);
				FillLayerBuffer(*op, op->NeuronsD1, 300000ull + seed, batchSize);	// non-zero, the training forward must zero it

				const auto fwdOptThrows = ForwardThrows(true);

				std::vector<Float> fwdOpt;
				if (!fwdOptThrows)
				{
					Collect(*op, op->Neurons, batchSize, fwdOpt);

#ifndef DNN_LEAN
					std::vector<Float> grads;
					Collect(*op, op->NeuronsD1, batchSize, grads);
					auto notZeroed = 0ull;
					for (const auto v : grads)
						if (v != Float(0))
							notZeroed++;
					EXPECT_EQ(notZeroed, 0ull) << "forward (training): NeuronsD1 not zeroed";
#endif // DNN_LEAN
				}

				FillSentinel(op->Neurons);

				const auto fwdRefThrows = ForwardRefThrows(true);

				std::vector<Float> fwdRef;
				if (!fwdRefThrows)
					Collect(*op, op->Neurons, batchSize, fwdRef);

				if (fwdOptThrows && fwdRefThrows)
					GTEST_SKIP() << "forward (training): both implementations threw";
				else if (fwdOptThrows != fwdRefThrows)
					ADD_FAILURE() << "forward (training): throw mismatch, optimized threw = " << (fwdOptThrows ? std::string("true") : std::string("false")) + std::string(", reference threw = ") << (fwdRefThrows ? std::string("true") : std::string("false"));
				else
					ExpectClose(fwdOpt, fwdRef, std::string("forward (training)"), Tolerance());
			}

			// ---- forward: optimized (inference, oneDNN) vs reference ----
			void ForwardInference()
			{
				FillFirstInput(inFirst->Neurons);
				FillSecondInput(inSecond->Neurons);
				FillSentinel(op->Neurons);

				// the reference runs with inference semantics (training = false) so that
				// a drop-path layer applies its full-depth scales just like the optimized
				// inference forward does
				if (ForwardRefThrows(false))
					GTEST_SKIP() << "forward (inference): the reference does not support this broadcast configuration";

				std::vector<Float> inferRef;
				Collect(*op, op->Neurons, batchSize, inferRef);

				FillSentinel(op->Neurons);

				if (ForwardThrows(false))
					ADD_FAILURE() << "forward (inference): throw mismatch, optimized threw = true, reference threw = false";
				else
				{
					std::vector<Float> inferOpt;
					Collect(*op, op->Neurons, batchSize, inferOpt);
					ExpectClose(inferOpt, inferRef, std::string("forward (inference)"), Tolerance());
				}
			}

			// ---- backward: optimized vs reference ----
			void BackwardProp()
			{
				auto PrepareBackward = [&]()
				{
					op->NeuronsD1.resize(batchSize, op->C + VectorSize, op->H, op->W, dnnl::memory::data_type::f32, BlockedFmt, engine);
					FillLayerBuffer(*op, op->NeuronsD1, 400000ull + seed, batchSize);

					inFirst->NeuronsD1.resize(batchSize, cfg.C1 + VectorSize, cfg.H1, cfg.W1, dnnl::memory::data_type::f32, BlockedFmt, engine);
					inSecond->NeuronsD1.resize(batchSize, cfg.C2 + VectorSize, cfg.H2, cfg.W2, dnnl::memory::data_type::f32, BlockedFmt, engine);
					FillFirstInput(inFirst->NeuronsD1);
					FillSecondInput(inSecond->NeuronsD1);
				};

				std::vector<Float> inFirstBwdOpt, inFirstBwdRef, inSecondBwdOpt, inSecondBwdRef;

				// the backward passes read the forward input values (e.g. the other
				// input factor for Multiply, the divisor for Divide), so fill them too
				FillFirstInput(inFirst->Neurons);
				FillSecondInput(inSecond->Neurons);

				PrepareBackward();

				const auto bwdOptThrows = BackwardThrows();

				if (!bwdOptThrows)
				{
					Collect(*inFirst, inFirst->NeuronsD1, batchSize, inFirstBwdOpt);
					Collect(*inSecond, inSecond->NeuronsD1, batchSize, inSecondBwdOpt);
				}

				PrepareBackward();

				const auto bwdRefThrows = BackwardRefThrows();

				if (!bwdRefThrows)
				{
					Collect(*inFirst, inFirst->NeuronsD1, batchSize, inFirstBwdRef);
					Collect(*inSecond, inSecond->NeuronsD1, batchSize, inSecondBwdRef);
				}

				if (bwdOptThrows && bwdRefThrows)
					GTEST_SKIP() << "backward: both implementations threw";
				else if (bwdOptThrows != bwdRefThrows)
					ADD_FAILURE() << "backward: throw mismatch, optimized threw = " << (bwdOptThrows ? std::string("true") : std::string("false")) + std::string(", reference threw = ") << (bwdRefThrows ? std::string("true") : std::string("false"));
				else
				{
					ExpectClose(inFirstBwdOpt, inFirstBwdRef, std::string("backward: first input gradients"), Tolerance());
					ExpectClose(inSecondBwdOpt, inSecondBwdRef, std::string("backward: second input gradients"), Tolerance());
				}
			}

			dnnl::engine engine{ dnnl::engine::kind::cpu, 0 };
			dnnl::stream stream{ engine };
			dnn::Device device{ engine, stream };

			BroadcastConfig cfg{};
			UInt64 batchSize{};
			UInt64 seed{};
			dnnl::memory::format_tag format{};

			std::unique_ptr<Input> inFirst;
			std::unique_ptr<Input> inSecond;
			std::unique_ptr<OpLayer> op;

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
	}
}
