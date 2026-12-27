//
// ReductionTest.cpp - correctness tests for the dnn::Reduction backward pass:
// the optimized BackwardProp against the BackwardPropRef reference
// implementations for every supported reduction operation (mean/avg, max,
// min, mul and sum). The sweep over operations, memory formats and batch sizes
// lives in this file.
//
#include "OperationTest.h"

#include "Reduction.h"

namespace
{
	// Input layer that honours the requested memory format when building its
	// descriptors, so blocked layouts are filled and read back consistently.
	class ReductionTestInput final : public dnn::Layer
	{
	public:
		ReductionTestInput(const dnn::Device& device, const dnnl::memory::format_tag format, const std::string& name, const dnn::UInt64 c, const dnn::UInt64 d, const dnn::UInt64 h, const dnn::UInt64 w) :
			Layer(device, format, name, dnn::LayerTypes::Input, 0, 0, c, d, h, w, 0, 0, 0, std::vector<dnn::Layer*>())
		{
		}

		std::string GetDescription() const final override
		{
			return GetDescriptionHeader();
		}

		dnn::UInt64 FanIn() const final override
		{
			return 1;
		}

		dnn::UInt64 FanOut() const final override
		{
			return CDHW();
		}

		void InitializeDescriptors(const dnn::UInt64 batchSize) final override
		{
			ChosenFormat = NeuronsFormat == dnnl::memory::format_tag::any ? dnn::BlockedFmt : dnn::PlainFmt;
			DstMemDesc = std::make_unique<dnnl::memory::desc>(dnnl::memory::desc(dnnl::memory::dims({ int(batchSize), int(C), int(H), int(W) }), dnnl::memory::data_type::f32, ChosenFormat));
			DiffDstMemDesc = std::make_unique<dnnl::memory::desc>(dnnl::memory::desc(dnnl::memory::dims({ int(batchSize), int(C), int(H), int(W) }), dnnl::memory::data_type::f32, ChosenFormat));
		}

		void ForwardProp(const dnn::UInt64 batchSize, const bool training) override
		{
			DNN_UNREF_PAR(batchSize);
			DNN_UNREF_PAR(training);
		}

		void BackwardProp(const dnn::UInt64 batchSize) override
		{
			DNN_UNREF_PAR(batchSize);
		}
	};

	struct ReductionConfig
	{
		dnn::UInt64 C;
		dnn::UInt64 H;
		dnn::UInt64 W;
		bool Zeros;
	};

	inline const std::vector<ReductionConfig>& ReductionConfigs()
	{
		static const std::vector<ReductionConfig> configs =
		{
			{ 1ull, 5ull, 7ull, false },	// single channel
			{ 16ull, 5ull, 7ull, false },	// channel count multiple of VectorSize, spatial tail
			{ 13ull, 5ull, 7ull, false },	// channel count not a multiple of VectorSize
			{ 16ull, 4ull, 8ull, false },	// channel count and spatial size aligned
			{ 16ull, 5ull, 7ull, true },	// same, with zero channels exercising the product rule
			{ 13ull, 5ull, 7ull, true },	// same, with zero channels and padded tail
		};

		return configs;
	}

	struct ReductionTestParams
	{
		dnn::ReduceOperations op;
		dnn::UInt64 format;	// 0 = plain (nchw), 1 = blocked (nChw8c/nChw16c)
		dnn::UInt64 config;	// index into ReductionConfigs()
		dnn::UInt64 batch;	// batch size

		std::string ToString() const
		{
			const auto& cfg = ReductionConfigs()[config];
			std::ostringstream os;
			os << std::string(magic_enum::enum_name(op))
			   << std::string("_") << (format == 0ull ? std::string("plain") : std::string("blocked"))
			   << std::string("_C") << cfg.C << "x" << cfg.H << "x" << cfg.W
			   << std::string("_N") << batch;
			if (cfg.Zeros)
				os << std::string("_zeros");
			return os.str();
		}
	};

	inline std::ostream& operator<<(std::ostream& os, const ReductionTestParams& params)
	{
		return os << params.ToString();
	}

	struct ReductionTestName
	{
		template<typename ParamType>
		std::string operator()(const ::testing::TestParamInfo<ParamType>& info) const
		{
			std::ostringstream os;
			os << info.param;
			return os.str();
		}
	};

	inline ::testing::internal::ParamGenerator<ReductionTestParams> ReductionTestParamsGenerator()
	{
		const std::vector<dnn::ReduceOperations> ops =
		{
			dnn::ReduceOperations::Avg,
			dnn::ReduceOperations::Max,
			dnn::ReduceOperations::Min,
			dnn::ReduceOperations::Mul,
			dnn::ReduceOperations::Sum,
		};

		std::vector<ReductionTestParams> params;
		for (const auto op : ops)
			for (const auto format : { 0ull, 1ull })
				for (auto config = 0ull; config < ReductionConfigs().size(); config++)
					for (const auto batch : { 1ull, 3ull })
						params.push_back(ReductionTestParams{ op, format, config, batch });
		return ::testing::ValuesIn(params);
	}

	class ReductionTest : public ::testing::TestWithParam<ReductionTestParams>
	{
	protected:
		void SetUp() override
		{
			const auto& param = GetParam();
			cfg = ReductionConfigs()[param.config];
			batchSize = param.batch;
			format = param.format == 0ull ? dnn::PlainFmt : dnnl::memory::format_tag::any;
			seed = (param.format * 8ull + param.config) * 2ull + (batchSize == 1ull ? 0ull : 1ull);

			in = std::make_unique<ReductionTestInput>(device, format, "input", cfg.C, 1ull, cfg.H, cfg.W);
			in->SetBatchSize(batchSize);

			op = std::make_unique<dnn::Reduction>(device, format, "op", std::vector<dnn::Layer*>{ in.get() }, param.op);
			op->SetBatchSize(batchSize);

			// slack channels keep the vectorized tail writes in bounds
			in->Neurons.resize(batchSize, cfg.C + dnn::VectorSize, cfg.H, cfg.W, dnnl::memory::data_type::f32, dnn::BlockedFmt, engine);
			in->NeuronsD1.resize(batchSize, cfg.C + dnn::VectorSize, cfg.H, cfg.W, dnnl::memory::data_type::f32, dnn::BlockedFmt, engine);
			op->Neurons.resize(batchSize, op->C + dnn::VectorSize, op->H, op->W, dnnl::memory::data_type::f32, dnn::BlockedFmt, engine);
			op->NeuronsD1.resize(batchSize, op->C + dnn::VectorSize, op->H, op->W, dnnl::memory::data_type::f32, dnn::BlockedFmt, engine);
		}

		dnn::Float InputValue(const dnn::UInt64 n, const dnn::UInt64 c, const dnn::UInt64 h, const dnn::UInt64 w) const
		{
			auto value = dnn::test::TestValue(100000ull + seed, n, c, h, w);
			if (cfg.Zeros)
			{
				// one or two channels zeroed at different spatial positions
				if (c == 0ull && h == 1ull && w == 2ull)
					value = dnn::Float(0);
				if (c == 5ull && h == 3ull && w == 4ull)
					value = dnn::Float(0);
			}
			return value;
		}

		void PrepareBackward()
		{
			dnn::test::FillLayerBuffer(*in, in->Neurons, batchSize, [&](const dnn::UInt64 n, const dnn::UInt64 c, const dnn::UInt64 h, const dnn::UInt64 w)
			{
				return InputValue(n, c, h, w);
			});
			dnn::test::FillLayerBuffer(*in, in->NeuronsD1, batchSize, [&](const dnn::UInt64 n, const dnn::UInt64 c, const dnn::UInt64 h, const dnn::UInt64 w)
			{
				return dnn::test::TestValue(200000ull + seed, n, c, h, w);
			});
			dnn::test::FillLayerBuffer(*op, op->NeuronsD1, batchSize, [&](const dnn::UInt64 n, const dnn::UInt64 c, const dnn::UInt64 h, const dnn::UInt64 w)
			{
				return dnn::test::TestValue(300000ull + seed, n, c, h, w);
			});
		}

		dnnl::engine engine{ dnnl::engine::kind::cpu, 0 };
		dnnl::stream stream{ engine };
		dnn::Device device{ engine, stream };

		ReductionConfig cfg{};
		dnn::UInt64 batchSize{};
		dnn::UInt64 seed{};
		dnnl::memory::format_tag format{};

		std::unique_ptr<ReductionTestInput> in;
		std::unique_ptr<dnn::Reduction> op;
	};

	TEST_P(ReductionTest, BackwardPropMatchesReference)
	{
		PrepareBackward();
		op->BackwardProp(batchSize);
		std::vector<dnn::Float> opt;
		dnn::test::Collect(*in, in->NeuronsD1, batchSize, opt);

		PrepareBackward();
		op->BackwardPropRef(batchSize);
		std::vector<dnn::Float> ref;
		dnn::test::Collect(*in, in->NeuronsD1, batchSize, ref);

		dnn::test::ExpectClose(opt, ref, std::string("backward (") + std::string(magic_enum::enum_name(op->Op)) + std::string(")"));
	}

	INSTANTIATE_TEST_SUITE_P(Configs, ReductionTest,
		ReductionTestParamsGenerator(),
		ReductionTestName{});
}
