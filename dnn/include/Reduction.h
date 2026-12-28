#pragma once
#include "Layer.h"

namespace dnn
{
	class Reduction final : public Layer
	{
	private:
		std::unique_ptr<dnnl::reduction::primitive_desc> fwdDesc;
		std::unordered_map<int, dnnl::memory> fwdArgs;
		std::unique_ptr<dnnl::binary::primitive_desc> bwdAddDesc;
		std::unordered_map<int, dnnl::memory> bwdAddArgs;
#ifdef DNN_CACHE_PRIMITIVES
		std::unique_ptr<dnnl::reduction> fwd;
		std::unique_ptr<dnnl::binary> bwdAdd; 
#endif
		dnnl::algorithm algorithm; 
		FloatVector scale0;
		FloatVector scale1;
	public:
		const ReduceOperations Op;
		const Float P;
		const Float Eps;

		Reduction(const dnn::Device& device, const dnnl::memory::format_tag format, const std::string& name, const std::vector<Layer*>& inputs, const ReduceOperations op, const Float p = Float(0), const Float eps = Float(0)) :
			Layer(device, format, name, LayerTypes::Reduction, 0, 0, 1, inputs[0]->D, inputs[0]->H, inputs[0]->W, 0, 0, 0, inputs),
			Op(op),
			Eps(eps),
			P(p),
			algorithm(dnnl::algorithm::reduction_mean),
			scale0(FloatVector(1, Float(1))),
			scale1(FloatVector(1, (Float(1) / Float(inputs[0]->C))))
		{
			FwdInferenceWeight = Float(5);
			FwdTrainingWeight = Float(10);
			BwdTrainingWeight = Float(10);
		}

		void UpdateResolution() final override
		{
			D = Inputs[0]->D;
			H = Inputs[0]->H;
			W = Inputs[0]->W;
		}

		std::string GetDescription() const final override
		{
			return GetDescriptionHeader().append(nwl + std::string(" Operation:  ") + tab + std::string(magic_enum::enum_name<ReduceOperations>(Op)));
		}

		UInt64 FanIn() const final override
		{
			return 1;
		}

		UInt64 FanOut() const  final override
		{
			return 1;
		}

		void InitializeDescriptors(const UInt64 batchSize)  final override
		{
			if (GetMemoryNDims(*InputLayer->DstMemDesc) == 2)
			{
				ChosenFormat = dnnl::memory::format_tag::nc;

				DstMemDesc = std::make_unique<dnnl::memory::desc>(dnnl::memory::desc(dnnl::memory::dims({ dnnl::memory::dim(batchSize), dnnl::memory::dim(C) }), dnnl::memory::data_type::f32, ChosenFormat));
				DiffDstMemDesc = std::make_unique<dnnl::memory::desc>(dnnl::memory::desc(dnnl::memory::dims({ dnnl::memory::dim(batchSize), dnnl::memory::dim(C) }), dnnl::memory::data_type::f32, ChosenFormat));
			}
			else
			{
				if (NeuronsFormat == dnnl::memory::format_tag::any)
				{
					ChosenFormat = GetMemoryFormat(*InputLayer->DstMemDesc);
					if (ChosenFormat != GetMemoryFormat(*InputLayer->DiffDstMemDesc))
						throw std::invalid_argument("Src and Diff format are different in " + std::string(magic_enum::enum_name<LayerTypes>(LayerType)) + " layer " + Name);
				}
				else
					ChosenFormat = PlainFmt;

				DstMemDesc = std::make_unique<dnnl::memory::desc>(dnnl::memory::desc(dnnl::memory::dims({ dnnl::memory::dim(batchSize), dnnl::memory::dim(C), dnnl::memory::dim(H), dnnl::memory::dim(W) }), dnnl::memory::data_type::f32, ChosenFormat));
				DiffDstMemDesc = std::make_unique<dnnl::memory::desc>(dnnl::memory::desc(dnnl::memory::dims({ dnnl::memory::dim(batchSize), dnnl::memory::dim(C), dnnl::memory::dim(H), dnnl::memory::dim(W) }), dnnl::memory::data_type::f32, ChosenFormat));
			}

			switch (Op)
			{
			case ReduceOperations::Avg:
				algorithm = dnnl::algorithm::reduction_mean;
				break;
			case ReduceOperations::Max:
				algorithm = dnnl::algorithm::reduction_max;
				break;
			case ReduceOperations::Min:
				algorithm = dnnl::algorithm::reduction_min;
				break;
            case ReduceOperations::Mul:
				algorithm = dnnl::algorithm::reduction_mul;
				break;			
			case ReduceOperations::Sum:
				algorithm = dnnl::algorithm::reduction_sum;
				break;
			}

			fwdDesc = std::make_unique<dnnl::reduction::primitive_desc>(dnnl::reduction::primitive_desc(Device.engine, algorithm, *InputLayer->DstMemDesc, *DstMemDesc, P, Eps));

			dnnl::primitive_attr attr;
			attr.set_scales_mask(DNNL_ARG_SRC_0, 0);
			attr.set_scales_mask(DNNL_ARG_SRC_1, 0);
			bwdAddDesc = std::make_unique<dnnl::binary::primitive_desc>(dnnl::binary::primitive_desc(Device.engine, dnnl::algorithm::binary_add, *InputLayer->DiffDstMemDesc, *DiffDstMemDesc, *InputLayer->DiffDstMemDesc, attr));

            #ifdef DNN_CACHE_PRIMITIVES
			fwd = std::make_unique<dnnl::reduction>(dnnl::reduction(*fwdDesc));
			bwdAdd = std::make_unique<dnnl::binary>(dnnl::binary(*bwdAddDesc));
#endif

			DstMemDesc = std::make_unique<dnnl::memory::desc>(fwdDesc->dst_desc());
			DiffDstMemDesc = std::make_unique<dnnl::memory::desc>(fwdDesc->dst_desc());

			fwdArgs = std::unordered_map<int, dnnl::memory>{ { DNNL_ARG_SRC, dnnl::memory(*InputLayer->DstMemDesc, Device.engine, InputLayer->Neurons.data()) }, { DNNL_ARG_DST, dnnl::memory(*DstMemDesc, Device.engine, Neurons.data()) } };
			bwdAddArgs = std::unordered_map<int, dnnl::memory>{ { DNNL_ARG_SRC_0, dnnl::memory(*InputLayer->DiffDstMemDesc, Device.engine, InputLayer->NeuronsD1.data()) }, { DNNL_ARG_SRC_1, dnnl::memory(*DiffDstMemDesc, Device.engine, NeuronsD1.data()) }, { DNNL_ARG_DST, dnnl::memory(*InputLayer->DiffDstMemDesc, Device.engine, InputLayer->NeuronsD1.data()) }, { DNNL_ARG_ATTR_SCALES | DNNL_ARG_SRC_0, dnnl::memory(dnnl::memory::desc(dnnl::memory::dims({ dnnl::memory::dim(1) }), dnnl::memory::data_type::f32, dnnl::memory::format_tag::x), Device.engine, scale0.data()) }, { DNNL_ARG_ATTR_SCALES | DNNL_ARG_SRC_1, dnnl::memory(dnnl::memory::desc(dnnl::memory::dims({ dnnl::memory::dim(1) }), dnnl::memory::data_type::f32, dnnl::memory::format_tag::x), Device.engine, scale1.data()) } };
		}

		void ForwardProp(const UInt64 batchSize, const bool training) final override
		{
#ifdef DNN_CACHE_PRIMITIVES
			fwd->execute(Device.stream, fwdArgs);
#else
			dnnl::reduction(*fwdDesc).execute(Device.stream, fwdArgs);
#endif
			Device.stream.wait();

#ifndef DNN_LEAN
			if (training)
				fast_memzero(NeuronsD1.data(), PaddedCDHW() * batchSize * sizeof(Float));
#endif
		}

        void BackwardProp(const UInt64 batchSize) final override
		{
#ifdef DNN_LEAN
			ZeroGradientMulti(batchSize);
#endif // DNN_LEAN

            switch (Op)
				{
				case ReduceOperations::Avg:
					BackwardPropAvg(batchSize);
					break;
				case ReduceOperations::Max:
					BackwardPropMax(batchSize);
					break;
				case ReduceOperations::Min:
					BackwardPropMin(batchSize);
					break;
                case ReduceOperations::Mul:
					BackwardPropMul(batchSize);
					break;
				case ReduceOperations::Sum:
					BackwardPropSum(batchSize);
					break;
				}

#ifdef DNN_LEAN
			ReleaseGradient();
#endif // DNN_LEAN
		}

#ifdef DNN_BUILD_TESTS
        void BackwardPropRef(const UInt64 batchSize) 
        {
#ifdef DNN_LEAN
			ZeroGradientMulti(batchSize);
#endif // DNN_LEAN

			switch (Op)
			{
			case ReduceOperations::Avg:
				BackwardPropAvgRef(batchSize);
				break;
			case ReduceOperations::Max:
				BackwardPropMaxRef(batchSize);
				break;
			case ReduceOperations::Min:
				BackwardPropMinRef(batchSize);
				break;
            case ReduceOperations::Mul:
				BackwardPropMulRef(batchSize);
				break;
			case ReduceOperations::Sum:
				BackwardPropSumRef(batchSize);
				break;
			}

#ifdef DNN_LEAN
			ReleaseGradient();
#endif // DNN_LEAN
		}
#endif // DNN_BUILD_TESTS

#ifdef DNN_BUILD_TESTS
		void BackwardPropAvgRef(const UInt64 batchSize)
		{
			const auto plain = IsPlainFormat();
			const auto factor = Float(1) / Float(InputLayer->C);
			const auto threads = GetThreads(batchSize, GetElementsCount(), BwdTrainingWeight);

			if (!plain)
				for_i(batchSize, threads, [=](UInt64 n)
				{
					for (auto c = 0ull; c < InputLayerBwd->C; c++)
						for (auto h = 0ull; h < H; h++)
							for (auto w = 0ull; w < W; w++)
								InputLayerBwd->NeuronsD1[InputLayerBwd->OffsetPaddedMem(n, c, h, w)] += NeuronsD1[OffsetPaddedMem(n, 0, h, w)] * factor;
				});
			else
				for_i(batchSize, threads, [=](UInt64 n)
				{
                    for (auto c = 0ull; c < InputLayerBwd->C; c++)
						for (auto h = 0ull; h < H; h++)
							for (auto w = 0ull; w < W; w++)
								InputLayerBwd->NeuronsD1[InputLayerBwd->OffsetPlainMem(n, c, h, w)] += NeuronsD1[OffsetPlainMem(n, 0, h, w)] * factor;
				});
		}
#endif // DNN_BUILD_TESTS

		void BackwardPropAvg(const UInt64 batchSize)
		{
			DNN_UNREF_PAR(batchSize);

#ifdef DNN_CACHE_PRIMITIVES
			bwdAdd->execute(Device.stream, std::unordered_map<int, dnnl::memory>{ { DNNL_ARG_SRC_0, dnnl::memory(*InputLayerBwd->DiffDstMemDesc, Device.engine, InputLayerBwd->NeuronsD1.data()) }, { DNNL_ARG_SRC_1, dnnl::memory(*DiffDstMemDesc, Device.engine, NeuronsD1.data()) }, { DNNL_ARG_DST, dnnl::memory(*InputLayerBwd->DiffDstMemDesc, Device.engine, InputLayerBwd->NeuronsD1.data()) }, { DNNL_ARG_ATTR_SCALES | DNNL_ARG_SRC_0, dnnl::memory(dnnl::memory::desc(dnnl::memory::dims({ dnnl::memory::dim(1) }), dnnl::memory::data_type::f32, dnnl::memory::format_tag::x), Device.engine, scale0.data()) }, { DNNL_ARG_ATTR_SCALES | DNNL_ARG_SRC_1, dnnl::memory(dnnl::memory::desc(dnnl::memory::dims({ dnnl::memory::dim(1) }), dnnl::memory::data_type::f32, dnnl::memory::format_tag::x), Device.engine, scale1.data()) } });
#else
			dnnl::binary(*bwdAddDesc).execute(Device.stream, std::unordered_map<int, dnnl::memory>{ { DNNL_ARG_SRC_0, dnnl::memory(*InputLayerBwd->DiffDstMemDesc, Device.engine, InputLayerBwd->NeuronsD1.data()) }, { DNNL_ARG_SRC_1, dnnl::memory(*DiffDstMemDesc, Device.engine, NeuronsD1.data()) }, { DNNL_ARG_DST, dnnl::memory(*InputLayerBwd->DiffDstMemDesc, Device.engine, InputLayerBwd->NeuronsD1.data()) }, { DNNL_ARG_ATTR_SCALES | DNNL_ARG_SRC_0, dnnl::memory(dnnl::memory::desc(dnnl::memory::dims({ dnnl::memory::dim(1) }), dnnl::memory::data_type::f32, dnnl::memory::format_tag::x), Device.engine, scale0.data()) }, { DNNL_ARG_ATTR_SCALES | DNNL_ARG_SRC_1, dnnl::memory(dnnl::memory::desc(dnnl::memory::dims({ dnnl::memory::dim(1) }), dnnl::memory::data_type::f32, dnnl::memory::format_tag::x), Device.engine, scale1.data()) } });
#endif
			Device.stream.wait();
		}

#ifdef DNN_BUILD_TESTS
		void BackwardPropMaxRef(const UInt64 batchSize)
		{
			const auto plain = IsPlainFormat();
			const auto threads = GetThreads(batchSize, GetElementsCount(), BwdTrainingWeight);

			if (!plain)
				for_i(batchSize, threads, [=](UInt64 n)
				{
					for (auto c = 0ull; c < InputLayerBwd->C; c++)
						for (auto h = 0ull; h < H; h++)
							for (auto w = 0ull; w < W; w++)
								InputLayerBwd->NeuronsD1[InputLayerBwd->OffsetPaddedMem(n, c, h, w)] += (InputLayer->Neurons[InputLayer->OffsetPaddedMem(n, c, h, w)] == Neurons[OffsetPaddedMem(n, 0, h, w)] ? NeuronsD1[OffsetPaddedMem(n, 0, h, w)] : Float(0));
				});
			else
                for_i(batchSize, threads, [=](UInt64 n)
				{
					for (auto c = 0ull; c < InputLayerBwd->C; c++)
						for (auto h = 0ull; h < H; h++)
							for (auto w = 0ull; w < W; w++)
								InputLayerBwd->NeuronsD1[InputLayerBwd->OffsetPlainMem(n, c, h, w)] += (InputLayer->Neurons[InputLayer->OffsetPlainMem(n, c, h, w)] == Neurons[OffsetPlainMem(n, 0, h, w)] ? NeuronsD1[OffsetPlainMem(n, 0, h, w)] : Float(0));
				});
		}
#endif // DNN_BUILD_TESTS

		void BackwardPropMax(const UInt64 batchSize)
		{
			const auto plain = IsPlainFormat();
			const auto strideHW = HW() * VectorSize;
			const auto threads = GetThreads(batchSize, GetElementsCount(), BwdTrainingWeight);
			const bool padded = InputLayerBwd->PaddedC == InputLayerBwd->C;

			if (!plain)
				for_i(batchSize, threads, [=](UInt64 n)
				{
					const auto outputOffset = OffsetPaddedMem(n, 0, 0, 0);

					if (padded)
						for (auto c = 0ull; c < InputLayerBwd->PaddedC; c += VectorSize)
						{
							const auto inputOffset = InputLayerBwd->OffsetPaddedMem(n, c, 0, 0);

							for (auto hw = 0ull; hw < strideHW; hw += VectorSize)
							{
								auto inputNeurons = VecFloat().load_a(&InputLayer->Neurons[hw + inputOffset]);
								auto inputNeuronsD1 = VecFloat().load_a(&InputLayerBwd->NeuronsD1[hw + inputOffset]);

								if_add(inputNeurons == Neurons[hw + outputOffset], inputNeuronsD1, NeuronsD1[hw + outputOffset]).store_a(&InputLayerBwd->NeuronsD1[hw + inputOffset]);
							}
						}
					else
						for (auto c = 0ull; c < InputLayerBwd->C; c++)
							for (auto h = 0ull; h < H; h++)
								for (auto w = 0ull; w < W; w++)
									InputLayerBwd->NeuronsD1[InputLayerBwd->OffsetPaddedMem(n, c, h, w)] += (InputLayer->Neurons[InputLayer->OffsetPaddedMem(n, c, h, w)] == Neurons[OffsetPaddedMem(n, 0, h, w)] ? NeuronsD1[OffsetPaddedMem(n, 0, h, w)] : Float(0));
				});
			else
				for_i(batchSize, threads, [=](UInt64 n)
				{
                    for (auto c = 0ull; c < InputLayerBwd->C; c++)
						for (auto h = 0ull; h < H; h++)
							for (auto w = 0ull; w < W; w++)
								InputLayerBwd->NeuronsD1[InputLayerBwd->OffsetPlainMem(n, c, h, w)] += (InputLayer->Neurons[InputLayer->OffsetPlainMem(n, c, h, w)] == Neurons[OffsetPlainMem(n, 0, h, w)] ? NeuronsD1[OffsetPlainMem(n, 0, h, w)] : Float(0));
				});
		}

#ifdef DNN_BUILD_TESTS
		void BackwardPropMinRef(const UInt64 batchSize)
		{
			const auto plain = IsPlainFormat();
            const auto threads = GetThreads(batchSize, GetElementsCount(), BwdTrainingWeight);

			if (!plain)
				for_i(batchSize, threads, [=](UInt64 n)
				{
					for (auto c = 0ull; c < InputLayerBwd->C; c++)
						for (auto h = 0ull; h < H; h++)
							for (auto w = 0ull; w < W; w++)
								InputLayerBwd->NeuronsD1[InputLayerBwd->OffsetPaddedMem(n, c, h, w)] += (InputLayer->Neurons[InputLayer->OffsetPaddedMem(n, c, h, w)] == Neurons[OffsetPaddedMem(n, 0, h, w)] ? NeuronsD1[OffsetPaddedMem(n, 0, h, w)] : Float(0));
				});
			else
                for_i(batchSize, threads, [=](UInt64 n)
				{
					for (auto c = 0ull; c < InputLayerBwd->C; c++)
						for (auto h = 0ull; h < H; h++)
							for (auto w = 0ull; w < W; w++)
								InputLayerBwd->NeuronsD1[InputLayerBwd->OffsetPlainMem(n, c, h, w)] += (InputLayer->Neurons[InputLayer->OffsetPlainMem(n, c, h, w)] == Neurons[OffsetPlainMem(n, 0, h, w)] ? NeuronsD1[OffsetPlainMem(n, 0, h, w)] : Float(0));
				});
		}
#endif // DNN_BUILD_TESTS

		void BackwardPropMin(const UInt64 batchSize)
		{
			const auto plain = IsPlainFormat();
			const auto strideHW = HW() * VectorSize;
			const auto threads = GetThreads(batchSize, GetElementsCount(), BwdTrainingWeight);
			const bool padded = InputLayerBwd->PaddedC == InputLayerBwd->C;

			if (!plain)
				for_i(batchSize, threads, [=](UInt64 n)
				{
					const auto outputOffset = OffsetPaddedMem(n, 0, 0, 0);

					if (padded)
						for (auto c = 0ull; c < InputLayerBwd->PaddedC; c += VectorSize)
						{
							const auto inputOffset = InputLayerBwd->OffsetPaddedMem(n, c, 0, 0);
								
							for (auto hw = 0ull; hw < strideHW; hw += VectorSize)
							{
								auto inputNeurons = VecFloat().load_a(&InputLayer->Neurons[hw + inputOffset]);
								auto inputNeuronsD1 = VecFloat().load_a(&InputLayerBwd->NeuronsD1[hw + inputOffset]);

								if_add(inputNeurons == Neurons[hw + outputOffset], inputNeuronsD1, NeuronsD1[hw + outputOffset]).store_a(&InputLayerBwd->NeuronsD1[hw + inputOffset]);
							}
						}
					else
						for (auto c = 0ull; c < InputLayerBwd->C; c++)
							for (auto h = 0ull; h < H; h++)
								for (auto w = 0ull; w < W; w++)
									InputLayerBwd->NeuronsD1[InputLayer->OffsetPaddedMem(n, c, h, w)] += (InputLayer->Neurons[InputLayer->OffsetPaddedMem(n, c, h, w)] == Neurons[OffsetPaddedMem(n, 0, h, w)] ? NeuronsD1[OffsetPaddedMem(n, 0, h, w)] : Float(0));
				});
			else
				for_i(batchSize, threads, [=](UInt64 n)
				{
                    for (auto c = 0ull; c < InputLayerBwd->C; c++)
						for (auto h = 0ull; h < H; h++)
							for (auto w = 0ull; w < W; w++)
								InputLayerBwd->NeuronsD1[InputLayerBwd->OffsetPlainMem(n, c, h, w)] += (InputLayer->Neurons[InputLayer->OffsetPlainMem(n, c, h, w)] == Neurons[OffsetPlainMem(n, 0, h, w)] ? NeuronsD1[OffsetPlainMem(n, 0, h, w)] : Float(0));
				});
		}

#ifdef DNN_BUILD_TESTS
		void BackwardPropSumRef(const UInt64 batchSize)
		{
			const auto plain = IsPlainFormat();
            const auto threads = GetThreads(batchSize, GetElementsCount(), BwdTrainingWeight);

			if (!plain)
				for_i(batchSize, threads, [=](UInt64 n)
				{
					for (auto c = 0ull; c < InputLayerBwd->C; c++)
						for (auto h = 0ull; h < H; h++)
							for (auto w = 0ull; w < W; w++)
								InputLayerBwd->NeuronsD1[InputLayerBwd->OffsetPaddedMem(n, c, h, w)] += NeuronsD1[OffsetPaddedMem(n, 0, h, w)];
				});
			else
                for_i(batchSize, threads, [=](UInt64 n)
				{
					for (auto c = 0ull; c < InputLayerBwd->C; c++)
						for (auto h = 0ull; h < H; h++)
							for (auto w = 0ull; w < W; w++)
								InputLayerBwd->NeuronsD1[InputLayerBwd->OffsetPlainMem(n, c, h, w)] += NeuronsD1[OffsetPlainMem(n, 0, h, w)];
				});
		}
#endif // DNN_BUILD_TESTS

		void BackwardPropSum(const UInt64 batchSize)
		{
			const auto plain = IsPlainFormat();
            const auto strideHW = HW() * VectorSize;
			const auto threads = GetThreads(batchSize, GetElementsCount(), BwdTrainingWeight);
			const bool padded = InputLayerBwd->PaddedC == InputLayerBwd->C;

			if (!plain)
				for_i(batchSize, threads, [=](UInt64 n)
				{
					const auto outputOffset = OffsetPaddedMem(n, 0, 0, 0);

					if (padded)
						for (auto c = 0ull; c < InputLayerBwd->PaddedC; c += VectorSize)
						{
							const auto inputOffset = InputLayerBwd->OffsetPaddedMem(n, c, 0, 0);

							for (auto hw = 0ull; hw < strideHW; hw += VectorSize)
							{
								auto inputNeuronsD1 = VecFloat().load_a(&InputLayerBwd->NeuronsD1[hw + inputOffset]);

								inputNeuronsD1 += NeuronsD1[hw + outputOffset];
								inputNeuronsD1.store_a(&InputLayerBwd->NeuronsD1[hw + inputOffset]);
							}
						}
					else
						for (auto c = 0ull; c < InputLayerBwd->C; c++)
							for (auto h = 0ull; h < H; h++)
								for (auto w = 0ull; w < W; w++)
									InputLayerBwd->NeuronsD1[InputLayerBwd->OffsetPaddedMem(n, c, h, w)] += NeuronsD1[OffsetPaddedMem(n, 0, h, w)];
				});
			else
                for_i(batchSize, threads, [=](UInt64 n)
				{
					for (auto c = 0ull; c < InputLayerBwd->C; c++)
						for (auto h = 0ull; h < H; h++)
							for (auto w = 0ull; w < W; w++)
								InputLayerBwd->NeuronsD1[InputLayerBwd->OffsetPlainMem(n, c, h, w)] += NeuronsD1[OffsetPlainMem(n, 0, h, w)];
				});
		}

#ifdef DNN_BUILD_TESTS
		void BackwardPropMulRef(const UInt64 batchSize)
		{
			const auto plain = IsPlainFormat();
			const auto threads = GetThreads(batchSize, GetElementsCount(), BwdTrainingWeight);

			if (!plain)
				for_i(batchSize, threads, [=](UInt64 n)
				{
					for (auto c = 0ull; c < InputLayerBwd->C; c++)
						for (auto h = 0ull; h < H; h++)
							for (auto w = 0ull; w < W; w++)
							{
								auto product = Float(1);
								for (auto j = 0ull; j < InputLayerBwd->C; j++)
									if (j != c)
										product *= InputLayer->Neurons[InputLayer->OffsetPaddedMem(n, j, h, w)];

								InputLayerBwd->NeuronsD1[InputLayerBwd->OffsetPaddedMem(n, c, h, w)] += NeuronsD1[OffsetPaddedMem(n, 0, h, w)] * product;
							}
				});
			else
				for_i(batchSize, threads, [=](UInt64 n)
				{
					for (auto c = 0ull; c < InputLayerBwd->C; c++)
						for (auto h = 0ull; h < H; h++)
							for (auto w = 0ull; w < W; w++)
							{
								auto product = Float(1);
								for (auto j = 0ull; j < InputLayerBwd->C; j++)
									if (j != c)
										product *= InputLayer->Neurons[InputLayer->OffsetPlainMem(n, j, h, w)];

								InputLayerBwd->NeuronsD1[InputLayerBwd->OffsetPlainMem(n, c, h, w)] += NeuronsD1[OffsetPlainMem(n, 0, h, w)] * product;
							}
				});
		}
#endif // DNN_BUILD_TESTS

		void BackwardPropMul(const UInt64 batchSize)
		{
			const auto plain = IsPlainFormat();
			const auto threads = GetThreads(batchSize, GetElementsCount(), BwdTrainingWeight);
			const auto hwCount = HW();

			if (!plain)
				for_i(batchSize, threads, [=](UInt64 n)
				{
					for (auto h = 0ull; h < H; h++)
						for (auto w = 0ull; w < W; w++)
						{
							auto product = Float(1);
							auto zeros = 0ull;
							for (auto c = 0ull; c < InputLayerBwd->C; c++)
							{
								const auto x = InputLayer->Neurons[InputLayer->OffsetPaddedMem(n, c, h, w)];
								if (x == Float(0))
									zeros++;
								else
									product *= x;
							}

							const auto dy = NeuronsD1[OffsetPaddedMem(n, 0, h, w)];
							for (auto c = 0ull; c < InputLayerBwd->C; c++)
							{
								const auto x = InputLayer->Neurons[InputLayer->OffsetPaddedMem(n, c, h, w)];
								const auto factor = zeros == 0ull ? (product / x) : (zeros == 1ull && x == Float(0) ? product : Float(0));
								InputLayerBwd->NeuronsD1[InputLayerBwd->OffsetPaddedMem(n, c, h, w)] += dy * factor;
							}
						}
				});
			else
				for_i(batchSize, threads, [=](UInt64 n)
				{
					const auto inputBase = InputLayer->OffsetPlainMem(n, 0, 0, 0);
					const auto outputBase = OffsetPlainMem(n, 0, 0, 0);
					const auto gradBase = InputLayerBwd->OffsetPlainMem(n, 0, 0, 0);

					for (auto hw = 0ull; hw < hwCount; hw += VectorSize)
					{
						if (hw + VectorSize <= hwCount)
						{
							auto product = VecFloat(Float(1));
							auto zeros = VecFloat(Float(0));
							for (auto c = 0ull; c < InputLayerBwd->C; c++)
							{
								const auto x = VecFloat().load(&InputLayer->Neurons[inputBase + (c * hwCount) + hw]);
								const auto isZero = (x == Float(0));
								product = select(isZero, product, product * x);
								zeros = if_add(isZero, zeros, VecFloat(Float(1)));
							}

							const auto dy = VecFloat().load(&NeuronsD1[outputBase + hw]);
							for (auto c = 0ull; c < InputLayerBwd->C; c++)
							{
								const auto x = VecFloat().load(&InputLayer->Neurons[inputBase + (c * hwCount) + hw]);
								const auto isZero = (x == Float(0));
								const auto safeX = select(isZero, VecFloat(Float(1)), x);
								const auto factor = select(zeros == Float(0), product / safeX, select((zeros == Float(1)) & isZero, product, VecZero));
								auto grad = VecFloat().load(&InputLayerBwd->NeuronsD1[gradBase + (c * hwCount) + hw]);
								grad += dy * factor;
								grad.store(&InputLayerBwd->NeuronsD1[gradBase + (c * hwCount) + hw]);
							}
						}
						else
						{
							for (auto i = hw; i < hwCount; i++)
							{
								auto product = Float(1);
								auto zeros = 0ull;
								for (auto c = 0ull; c < InputLayerBwd->C; c++)
								{
									const auto x = InputLayer->Neurons[inputBase + (c * hwCount) + i];
									if (x == Float(0))
										zeros++;
									else
										product *= x;
								}

								const auto dy = NeuronsD1[outputBase + i];
								for (auto c = 0ull; c < InputLayerBwd->C; c++)
								{
									const auto x = InputLayer->Neurons[inputBase + (c * hwCount) + i];
									const auto factor = zeros == 0ull ? (product / x) : (zeros == 1ull && x == Float(0) ? product : Float(0));
									InputLayerBwd->NeuronsD1[gradBase + (c * hwCount) + i] += dy * factor;
								}
							}
						}
					}
				});
		}
	};
}
