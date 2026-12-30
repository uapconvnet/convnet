#pragma once
#include "Layer.h"

namespace dnn
{
	class Multiply final : public Layer
	{
	private:
		std::unique_ptr<dnnl::binary::primitive_desc> fwdDesc;
		std::unordered_map<int, dnnl::memory> fwdArgs;
#ifdef DNN_CACHE_PRIMITIVES
		std::unique_ptr<dnnl::binary> fwd;
#endif
		bool IsScalarSecond() const noexcept
		{
			return Inputs[second]->C == 1 && Inputs[second]->H == 1 && Inputs[second]->W == 1;
		}
		
	public:
		const Byte first, second;
		
		Multiply(const dnn::Device& device, const dnnl::memory::format_tag format, const std::string& name, const std::vector<Layer*>& inputs) :
			Layer(device, format, name, LayerTypes::Multiply, 0, 0, inputs[GetFirst(inputs)]->C, inputs[GetFirst(inputs)]->D, inputs[GetFirst(inputs)]->H, inputs[GetFirst(inputs)]->W, 0, 0, 0, inputs),
			first(GetFirst(inputs)),
			second(GetSecond(inputs))
		{
			assert(Inputs.size() == 2);
			assert(Inputs[first]->D == 1);
			assert(Inputs[second]->D == 1);
			
			FwdInferenceWeight = Float(5);
			FwdTrainingWeight = Float(10);
			BwdTrainingWeight = Float(10);
		}

		void UpdateResolution() final override
		{
			H = Inputs[first]->H;
			W = Inputs[first]->W;
		}

		std::string GetDescription() const final override
		{
			return GetDescriptionHeader();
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
			if (GetMemoryNDims(*Inputs[first]->DstMemDesc) == 2)
			{
				ChosenFormat = dnnl::memory::format_tag::nc;

				DstMemDesc = std::make_unique<dnnl::memory::desc>(dnnl::memory::desc(dnnl::memory::dims({ dnnl::memory::dim(batchSize), dnnl::memory::dim(C) }), dnnl::memory::data_type::f32, ChosenFormat));
				DiffDstMemDesc = std::make_unique<dnnl::memory::desc>(dnnl::memory::desc(dnnl::memory::dims({ dnnl::memory::dim(batchSize), dnnl::memory::dim(C) }), dnnl::memory::data_type::f32, ChosenFormat));
			}
			else
			{
				if (NeuronsFormat == dnnl::memory::format_tag::any)
				{
					ChosenFormat = GetMemoryFormat(*Inputs[first]->DstMemDesc);
					if (ChosenFormat != GetMemoryFormat(*Inputs[first]->DiffDstMemDesc))
						throw std::invalid_argument("Src and Diff format are different in " + std::string(magic_enum::enum_name<LayerTypes>(LayerType)) + " layer " + Name);
				}
				else
					ChosenFormat = PlainFmt;

				DstMemDesc = std::make_unique<dnnl::memory::desc>(dnnl::memory::desc(dnnl::memory::dims({ dnnl::memory::dim(batchSize), dnnl::memory::dim(C), dnnl::memory::dim(H), dnnl::memory::dim(W) }), dnnl::memory::data_type::f32, ChosenFormat));
				DiffDstMemDesc = std::make_unique<dnnl::memory::desc>(dnnl::memory::desc(dnnl::memory::dims({ dnnl::memory::dim(batchSize), dnnl::memory::dim(C), dnnl::memory::dim(H), dnnl::memory::dim(W) }), dnnl::memory::data_type::f32, ChosenFormat));
			}

			fwdDesc = std::make_unique<dnnl::binary::primitive_desc>(dnnl::binary::primitive_desc(Device.engine, dnnl::algorithm::binary_mul, *Inputs[first]->DstMemDesc, *Inputs[second]->DstMemDesc, *DstMemDesc));

			DstMemDesc = std::make_unique<dnnl::memory::desc>(fwdDesc->dst_desc());
			DiffDstMemDesc = std::make_unique<dnnl::memory::desc>(fwdDesc->dst_desc());

			fwdArgs = std::unordered_map<int, dnnl::memory>{ { DNNL_ARG_SRC_0, dnnl::memory(*Inputs[first]->DstMemDesc, Device.engine, Inputs[first]->Neurons.data()) }, { DNNL_ARG_SRC_1, dnnl::memory(*Inputs[second]->DstMemDesc, Device.engine, Inputs[second]->Neurons.data()) }, { DNNL_ARG_DST, dnnl::memory(*DstMemDesc, Device.engine, Neurons.data()) } };

			/*
			dnnl::post_ops ops0;
			ops0.append_binary(dnnl::algorithm::binary_add, *Inputs[first]->DiffDstMemDesc);
			dnnl::primitive_attr attr0;
			attr0.set_post_ops(ops0);
			dnnl::post_ops ops1;
			ops1.append_binary(dnnl::algorithm::binary_add, *Inputs[second]->DiffDstMemDesc);
			dnnl::primitive_attr attr1;
			attr1.set_post_ops(ops1);
			
			bwd0Desc = std::make_unique<dnnl::binary::primitive_desc>(dnnl::binary::primitive_desc(Device.engine, dnnl::algorithm::binary_mul, *Inputs[second]->DiffDstMemDesc, *DiffDstMemDesc, *Inputs[first]->DiffDstMemDesc, attr0));
			if (!EqualDimensions(Inputs))
			{
				bwdReductionDesc = std::make_unique<dnnl::reduction::primitive_desc>(dnnl::reduction::primitive_desc(Device.engine, dnnl::algorithm::reduction_sum, *DiffDstMemDesc, *Inputs[second]->DiffDstMemDesc, Float(0), Float(0)));
				bwd1Desc = std::make_unique<dnnl::binary::primitive_desc>(dnnl::binary::primitive_desc(Device.engine, dnnl::algorithm::binary_mul, *Inputs[first]->DiffDstMemDesc, *DiffDstMemDesc, *Inputs[first]->DiffDstMemDesc, attr1));
			}
			else
				bwd1Desc = std::make_unique<dnnl::binary::primitive_desc>(dnnl::binary::primitive_desc(Device.engine, dnnl::algorithm::binary_mul, *Inputs[first]->DiffDstMemDesc, *DiffDstMemDesc, *Inputs[first]->DiffDstMemDesc, attr1));
			*/

#ifdef DNN_CACHE_PRIMITIVES
			fwd = std::make_unique<dnnl::binary>(dnnl::binary(*fwdDesc));
			
			/*
			bwd0 = std::make_unique<dnnl::binary>(dnnl::binary(*bwd0Desc));
			if (!EqualDimensions(Inputs))
				bwdReduction = std::make_unique<dnnl::reduction>(dnnl::reduction(*bwdReductionDesc));
			bwd1 = std::make_unique<dnnl::binary>(dnnl::binary(*bwd1Desc));
			*/
#endif
		}

/*
		void ForwardProp(const UInt batchSize, const bool training) final override
		{

#ifdef DNN_CACHE_PRIMITIVES
			fwd->execute(Device.stream, fwdArgs);
#else
			dnnl::binary(*fwdDesc).execute(Device.stream, fwdArgs);
#endif
			Device.stream.wait();

#ifndef DNN_LEAN
			if (training)
				fast_memzero(NeuronsD1.data(), PaddedCDHW() * batchSize * sizeof(Float));
#endif // DNN_LEAN
		}
*/

		void ForwardProp(const UInt64 batchSize, const bool training) final override
		{
			if (training)
			{
				const auto plain = IsPlainFormat();
				const auto strideHW = HW() * VectorSize;
				const auto threads = batchSize == 1ull ? 1ull : GetThreads(batchSize, GetElementsCount(), FwdTrainingWeight);

				if (!plain)
				{
					if (EqualChannels(Inputs))
					{
						if (EqualDimensions(Inputs))
						{
							for_i(batchSize, threads, [=](UInt64 n)
							{
								for (auto c = 0ull; c < PaddedC; c += VectorSize)
								{
									const auto outputOffset = OffsetPaddedMem(n, c, 0, 0);
									for (auto hw = outputOffset; hw < outputOffset + strideHW; hw += VectorSize)
									{
										(VecFloat().load_a(&Inputs[first]->Neurons[hw]) * VecFloat().load_a(&Inputs[second]->Neurons[hw])).store_a(&Neurons[hw]);
#ifndef DNN_LEAN
										VecZero.store_nt(&NeuronsD1[hw]);
#endif
									}
								}
							});
						}
						else
						{
							for_i(batchSize, threads, [=](UInt64 n)
							{
								for (auto c = 0ull; c < PaddedC; c += VectorSize)
								{
									const auto outputOffset = OffsetPaddedMem(n, c, 0, 0);
									const auto channelOffset = Inputs[second]->OffsetPaddedMem(n, c, 0, 0);
									for (auto hw = outputOffset; hw < outputOffset + strideHW; hw += VectorSize)
									{
										(VecFloat().load_a(&Inputs[first]->Neurons[hw]) * VecFloat().load_a(&Inputs[second]->Neurons[channelOffset])).store_a(&Neurons[hw]);
#ifndef DNN_LEAN
										VecZero.store_nt(&NeuronsD1[hw]);
#endif
									}
								}
							});
						}
					}
					else
					{
						if (EqualDimensions(Inputs))
						{
							for_i(batchSize, threads, [=](UInt64 n)
							{
								const auto channelOffset = Inputs[second]->OffsetPaddedMem(n, 0, 0, 0);
								for (auto c = 0ull; c < PaddedC; c += VectorSize)
								{
									const auto outputOffset = OffsetPaddedMem(n, c, 0, 0);
									for (auto hw = 0ull; hw < strideHW; hw += VectorSize)
									{
										(VecFloat().load_a(&Inputs[first]->Neurons[hw + outputOffset]) * Inputs[second]->Neurons[hw + channelOffset]).store_a(&Neurons[hw + outputOffset]);
#ifndef DNN_LEAN
										VecZero.store_nt(&NeuronsD1[hw + outputOffset]);
#endif
									}
								}
							});
						}
						else if (IsScalarSecond())
						{
							for_i(batchSize, threads, [=](UInt64 n)
							{
								const auto channelOffset = Inputs[second]->OffsetPaddedMem(n, 0, 0, 0);
								for (auto c = 0ull; c < PaddedC; c += VectorSize)
								{
									const auto outputOffset = OffsetPaddedMem(n, c, 0, 0);
									for (auto hw = outputOffset; hw < outputOffset + strideHW; hw += VectorSize)
									{
										(VecFloat().load_a(&Inputs[first]->Neurons[hw]) * VecFloat(Inputs[second]->Neurons[channelOffset])).store_a(&Neurons[hw]);
#ifndef DNN_LEAN
										VecZero.store_nt(&NeuronsD1[hw]);
#endif
									}
								}
							});
						}
						else
						{
							throw std::invalid_argument("Inputs have different dimensions in " + std::string(magic_enum::enum_name<LayerTypes>(LayerType)) + " layer " + Name);
						}
					}
				}
				else
				{
					if (EqualChannels(Inputs))
					{
						if (EqualDimensions(Inputs))
						{
							for_i(batchSize, threads, [=](UInt64 n)
							{
								for (auto c = 0ull; c < C; c++)
								{
									const auto outputOffset = OffsetPlainMem(n, c, 0, 0);
									PRAGMA_OMP_SIMD()
									for (auto hw = outputOffset; hw < outputOffset + HW(); hw++)
									{
										Neurons[hw] = Inputs[first]->Neurons[hw] * Inputs[second]->Neurons[hw];
#ifndef DNN_LEAN
										NeuronsD1[hw] = 0;
#endif
									}
								}
							});
						}
						else
						{
							for_i(batchSize, threads, [=](UInt64 n)
							{
								for (auto c = 0ull; c < C; c++)
								{
									const auto outputOffset = OffsetPlainMem(n, c, 0, 0);
									const auto channelOffset = Inputs[second]->OffsetPlainMem(n, c, 0, 0);
									PRAGMA_OMP_SIMD()
									for (auto hw = 0ull; hw < HW(); hw++)
									{
										Neurons[hw + outputOffset] = Inputs[first]->Neurons[hw + outputOffset] * Inputs[second]->Neurons[channelOffset];
#ifndef DNN_LEAN
										NeuronsD1[hw + outputOffset] = 0;
#endif
									}
								}
							});
						}
					}
					else
					{
						if (EqualDimensions(Inputs))
						{
							for_i(batchSize, threads, [=](UInt64 n)
							{
								const auto channelOffset = Inputs[second]->OffsetPlainMem(n, 0, 0, 0);
								for (auto c = 0ull; c < C; c++)
								{
									const auto outputOffset = OffsetPlainMem(n, c, 0, 0);
									PRAGMA_OMP_SIMD()
									for (auto hw = 0ull; hw < HW(); hw++)
									{
										Neurons[hw + outputOffset] = Inputs[first]->Neurons[hw + outputOffset] * Inputs[second]->Neurons[hw + channelOffset];
#ifndef DNN_LEAN
										NeuronsD1[hw + outputOffset] = 0;
#endif
									}
								}
							});
						}
						else if (IsScalarSecond())
						{
							for_i(batchSize, threads, [=](UInt64 n)
							{
								const auto channelOffset = Inputs[second]->OffsetPlainMem(n, 0, 0, 0);
								const auto scalar = Inputs[second]->Neurons[channelOffset];
								for (auto c = 0ull; c < C; c++)
								{
									const auto outputOffset = OffsetPlainMem(n, c, 0, 0);
									PRAGMA_OMP_SIMD()
									for (auto hw = outputOffset; hw < outputOffset + HW(); hw++)
									{
										Neurons[hw] = Inputs[first]->Neurons[hw] * scalar;
#ifndef DNN_LEAN
										NeuronsD1[hw] = 0;
#endif
									}
								}
							});
						}
						else
						{
							throw std::invalid_argument("Inputs have different dimensions in " + std::string(magic_enum::enum_name<LayerTypes>(LayerType)) + " layer " + Name);
						}
					}
				}
			}
			else
			{
#ifdef DNN_CACHE_PRIMITIVES
				fwd->execute(Device.stream, fwdArgs);
#else
				dnnl::binary(*fwdDesc).execute(Device.stream, fwdArgs);
#endif
				Device.stream.wait();
			}
		}


		void BackwardProp(const UInt64 batchSize)  final override
		{
#ifdef DNN_LEAN
			ZeroGradientMulti(batchSize);
#endif // DNN_LEAN

			const auto plain = IsPlainFormat();
			const auto strideHW = HW() * VectorSize;
			const auto threads = batchSize == 1ull ? 1ull :GetThreads(batchSize, GetElementsCount(), BwdTrainingWeight);

			if (EqualChannels(Inputs))
			{
				if (EqualDimensions(Inputs))
				{
					if (!plain)
						for_i(batchSize, threads, [=](UInt64 n)
						{
							VecFloat neuronsD1;
							for (auto c = 0ull; c < PaddedC; c += VectorSize)
							{
								const auto start = OffsetPaddedMem(n, c, 0, 0);
								for (auto hw = start; hw < start + strideHW; hw += VectorSize)
								{
									neuronsD1.load_a(&NeuronsD1[hw]);
									mul_add(neuronsD1, VecFloat().load_a(&Inputs[second]->Neurons[hw]), VecFloat().load_a(&InputsBwd[first]->NeuronsD1[hw])).store_a(&InputsBwd[first]->NeuronsD1[hw]);
									mul_add(neuronsD1, VecFloat().load_a(&Inputs[first]->Neurons[hw]), VecFloat().load_a(&InputsBwd[second]->NeuronsD1[hw])).store_a(&InputsBwd[second]->NeuronsD1[hw]);
								}
							}
						});
					else
						for_i(batchSize, threads, [=](UInt64 n)
						{
							for (auto c = 0ull; c < C; c++)
							{
								const auto outputOffset = OffsetPlainMem(n, c, 0, 0);
								PRAGMA_OMP_SIMD()
								for (auto hw = outputOffset; hw < outputOffset + HW(); hw++)
								{
									InputsBwd[first]->NeuronsD1[hw] += NeuronsD1[hw] * Inputs[second]->Neurons[hw];
									InputsBwd[second]->NeuronsD1[hw] += NeuronsD1[hw] * Inputs[first]->Neurons[hw];
								}
							}
						});
				}
				else
				{
					if (!plain)
						for_i(batchSize, threads, [=](UInt64 n)
						{
							VecFloat neuronsD1;
							for (auto c = 0ull; c < PaddedC; c += VectorSize)
							{
								const auto outputOffset = OffsetPaddedMem(n, c, 0, 0);
								const auto channelOffset = InputsBwd[second]->OffsetPaddedMem(n, c, 0, 0);
								for (auto hw = outputOffset; hw < outputOffset + strideHW; hw += VectorSize)
								{
									neuronsD1.load_a(&NeuronsD1[hw]);
									mul_add(neuronsD1, VecFloat().load_a(&Inputs[second]->Neurons[channelOffset]), VecFloat().load_a(&InputsBwd[first]->NeuronsD1[hw])).store_a(&InputsBwd[first]->NeuronsD1[hw]);
									mul_add(neuronsD1, VecFloat().load_a(&Inputs[first]->Neurons[hw]), VecFloat().load_a(&InputsBwd[second]->NeuronsD1[channelOffset])).store_a(&InputsBwd[second]->NeuronsD1[channelOffset]);
								}
							}
						});
					else
						for_i(batchSize, threads, [=](UInt64 n)
						{
							for (auto c = 0ull; c < C; c++)
							{
								const auto outputOffset = OffsetPlainMem(n, c, 0, 0);
								const auto channelOffset = InputsBwd[second]->OffsetPlainMem(n, c, 0, 0);
								auto sum = Float(0);
								PRAGMA_OMP_SIMD(reduction(+:sum))
								for (auto hw = outputOffset; hw < outputOffset + HW(); hw++)
								{
									InputsBwd[first]->NeuronsD1[hw] += NeuronsD1[hw] * Inputs[second]->Neurons[channelOffset];
									sum += NeuronsD1[hw] * Inputs[first]->Neurons[hw];
								}
								InputsBwd[second]->NeuronsD1[channelOffset] += sum;
							}
						});
				}
			}
			else
			{
				if (EqualDimensions(Inputs))
				{
					if (!plain)
						for_i(batchSize, threads, [=](UInt64 n)
						{
							const auto channelOffset = InputsBwd[second]->OffsetPaddedMem(n, 0, 0, 0);
							VecFloat neuronsD1;
							for (auto c = 0ull; c < PaddedC; c += VectorSize)
							{
								const auto outputOffset = OffsetPaddedMem(n, c, 0, 0);
								for (auto hw = 0ull; hw < strideHW; hw += VectorSize)
								{
									neuronsD1.load_a(&NeuronsD1[hw + outputOffset]);
									mul_add(neuronsD1, Inputs[second]->Neurons[hw + channelOffset], VecFloat().load_a(&InputsBwd[first]->NeuronsD1[hw + outputOffset])).store_a(&InputsBwd[first]->NeuronsD1[hw + outputOffset]);
									InputsBwd[second]->NeuronsD1[hw + channelOffset] += horizontal_add(neuronsD1 * VecFloat().load_a(&Inputs[first]->Neurons[hw + outputOffset]));
								}
							}
						});
					else
						for_i(batchSize, threads, [=](UInt64 n)
						{
							const auto channelOffset = InputsBwd[second]->OffsetPlainMem(n, 0, 0, 0);
							for (auto c = 0ull; c < C; c++)
							{
								const auto outputOffset = OffsetPlainMem(n, c, 0, 0);
								PRAGMA_OMP_SIMD()
								for (auto hw = 0ull; hw < HW(); hw++)
								{
									InputsBwd[first]->NeuronsD1[hw + outputOffset] += NeuronsD1[hw + outputOffset] * Inputs[second]->Neurons[hw + channelOffset];
									InputsBwd[second]->NeuronsD1[hw + channelOffset] += NeuronsD1[hw + outputOffset] * Inputs[first]->Neurons[hw + outputOffset];
								}
							}
						});
				}
				else if (IsScalarSecond())
				{
					if (!plain)
						for_i(batchSize, threads, [=](UInt64 n)
						{
							const auto channelOffset = InputsBwd[second]->OffsetPaddedMem(n, 0, 0, 0);
							const auto CFull = (C / VectorSize) * VectorSize;
							const auto scalarVec = VecFloat(Inputs[second]->Neurons[channelOffset]);
							VecFloat neuronsD1;
							auto sum = VecFloat(0);
							auto tailSum = Float(0);
							for (auto hw = 0ull; hw < strideHW; hw += VectorSize)
							{
								for (auto c = 0ull; c < CFull; c += VectorSize)
								{
									const auto outputOffset = OffsetPaddedMem(n, c, 0, 0);
									neuronsD1.load_a(&NeuronsD1[hw + outputOffset]);
									mul_add(neuronsD1, scalarVec, VecFloat().load_a(&InputsBwd[first]->NeuronsD1[hw + outputOffset])).store_a(&InputsBwd[first]->NeuronsD1[hw + outputOffset]);
									sum += neuronsD1 * VecFloat().load_a(&Inputs[first]->Neurons[hw + outputOffset]);
								}
								if (CFull < C)
								{
									const auto outputOffset = OffsetPaddedMem(n, CFull, 0, 0);
									neuronsD1.load_a(&NeuronsD1[hw + outputOffset]);
									mul_add(neuronsD1, scalarVec, VecFloat().load_a(&InputsBwd[first]->NeuronsD1[hw + outputOffset])).store_a(&InputsBwd[first]->NeuronsD1[hw + outputOffset]);
									for (auto k = 0ull; k < C - CFull; k++)
										tailSum += NeuronsD1[hw + outputOffset + k] * Inputs[first]->Neurons[hw + outputOffset + k];
								}
							}
							InputsBwd[second]->NeuronsD1[channelOffset] += horizontal_add(sum) + tailSum;
						});
					else
						for_i(batchSize, threads, [=](UInt64 n)
						{
							const auto channelOffset = InputsBwd[second]->OffsetPlainMem(n, 0, 0, 0);
							const auto scalar = Inputs[second]->Neurons[channelOffset];
							auto sum = Float(0);
							for (auto c = 0ull; c < C; c++)
							{
								const auto outputOffset = OffsetPlainMem(n, c, 0, 0);
								auto channelSum = Float(0);
								PRAGMA_OMP_SIMD(reduction(+:channelSum))
								for (auto hw = outputOffset; hw < outputOffset + HW(); hw++)
								{
									InputsBwd[first]->NeuronsD1[hw] += NeuronsD1[hw] * scalar;
									channelSum += NeuronsD1[hw] * Inputs[first]->Neurons[hw];
								}
								sum += channelSum;
							}
							InputsBwd[second]->NeuronsD1[channelOffset] += sum;
						});
				}
				else
				{
					throw std::invalid_argument("Inputs have different dimensions in " + std::string(magic_enum::enum_name<LayerTypes>(LayerType)) + " layer " + Name);
				}
			}
#ifdef DNN_LEAN
			ReleaseGradient();
#endif // DNN_LEAN
		}

		
/*
		void BackwardProp(const UInt batchSize)
		{
#ifdef DNN_LEAN
			ZeroGradientMulti(batchSize);
#endif
			if (EqualChannels(Inputs))
			{
				if (EqualDimensions(Inputs))
				{

#ifdef DNN_CACHE_PRIMITIVES
					bwd0->execute(Device.stream, std::unordered_map<int, dnnl::memory>{ { DNNL_ARG_SRC_0, dnnl::memory(*InputsBwd[second]->DiffDstMemDesc, Device.engine, InputsBwd[second]->NeuronsD1.data()) }, { DNNL_ARG_SRC_1, dnnl::memory(*DiffDstMemDesc, Device.engine, NeuronsD1.data()) }, { DNNL_ARG_DST, dnnl::memory(*InputsBwd[first]->DiffDstMemDesc, Device.engine, InputsBwd[first]->NeuronsD1.data()) }, { DNNL_ARG_ATTR_MULTIPLE_POST_OP(0) | DNNL_ARG_SRC_1, dnnl::memory(*InputsBwd[first]->DiffDstMemDesc, Device.engine, InputsBwd[first]->NeuronsD1.data()) } });
#else
					dnnl::binary(*bwd0Desc).execute(Device.stream, std::unordered_map<int, dnnl::memory>{ { DNNL_ARG_SRC_0, dnnl::memory(*InputsBwd[second]->DiffDstMemDesc, Device.engine, InputsBwd[second]->NeuronsD1.data()) }, { DNNL_ARG_SRC_1, dnnl::memory(*DiffDstMemDesc, Device.engine, NeuronsD1.data()) }, { DNNL_ARG_DST, dnnl::memory(*InputsBwd[first]->DiffDstMemDesc, Device.engine, InputsBwd[first]->NeuronsD1.data()) }, { DNNL_ARG_ATTR_MULTIPLE_POST_OP(0) | DNNL_ARG_SRC_1, dnnl::memory(*InputsBwd[first]->DiffDstMemDesc, Device.engine, InputsBwd[first]->NeuronsD1.data()) } });
#endif
					Device.stream.wait();

#ifdef DNN_CACHE_PRIMITIVES
					bwd1->execute(Device.stream, std::unordered_map<int, dnnl::memory>{ { DNNL_ARG_SRC_0, dnnl::memory(*InputsBwd[first]->DiffDstMemDesc, Device.engine, InputsBwd[first]->NeuronsD1.data()) }, { DNNL_ARG_SRC_1, dnnl::memory(*DiffDstMemDesc, Device.engine, NeuronsD1.data()) }, { DNNL_ARG_DST, dnnl::memory(*InputsBwd[second]->DiffDstMemDesc, Device.engine, InputsBwd[second]->NeuronsD1.data()) }, { DNNL_ARG_ATTR_MULTIPLE_POST_OP(0) | DNNL_ARG_SRC_1, dnnl::memory(*InputsBwd[second]->DiffDstMemDesc, Device.engine, InputsBwd[second]->NeuronsD1.data()) } });
#else
					dnnl::binary(*bwd1Desc).execute(Device.stream, std::unordered_map<int, dnnl::memory>{ { DNNL_ARG_SRC_0, dnnl::memory(*InputsBwd[first]->DiffDstMemDesc, Device.engine, InputsBwd[first]->NeuronsD1.data()) }, { DNNL_ARG_SRC_1, dnnl::memory(*DiffDstMemDesc, Device.engine, NeuronsD1.data()) }, { DNNL_ARG_DST, dnnl::memory(*InputsBwd[second]->DiffDstMemDesc, Device.engine, InputsBwd[second]->NeuronsD1.data()) }, { DNNL_ARG_ATTR_MULTIPLE_POST_OP(0) | DNNL_ARG_SRC_1, dnnl::memory(*InputsBwd[second]->DiffDstMemDesc, Device.engine, InputsBwd[second]->NeuronsD1.data()) } });
#endif
					Device.stream.wait();
				}
				else
				{
#ifdef DNN_CACHE_PRIMITIVES
					bwd0->execute(Device.stream, std::unordered_map<int, dnnl::memory>{ { DNNL_ARG_SRC_0, dnnl::memory(*InputsBwd[second]->DiffDstMemDesc, Device.engine, InputsBwd[second]->NeuronsD1.data()) }, { DNNL_ARG_SRC_1, dnnl::memory(*DiffDstMemDesc, Device.engine, NeuronsD1.data()) }, { DNNL_ARG_DST, dnnl::memory(*InputsBwd[first]->DiffDstMemDesc, Device.engine, InputsBwd[first]->NeuronsD1.data()) }, { DNNL_ARG_ATTR_MULTIPLE_POST_OP(0) | DNNL_ARG_SRC_1, dnnl::memory(*InputsBwd[first]->DiffDstMemDesc, Device.engine, InputsBwd[first]->NeuronsD1.data()) } });
#else
					dnnl::binary(*bwd0Desc).execute(Device.stream, std::unordered_map<int, dnnl::memory>{ { DNNL_ARG_SRC_0, dnnl::memory(*InputsBwd[second]->DiffDstMemDesc, Device.engine, InputsBwd[second]->NeuronsD1.data()) }, { DNNL_ARG_SRC_1, dnnl::memory(*DiffDstMemDesc, Device.engine, NeuronsD1.data()) }, { DNNL_ARG_DST, dnnl::memory(*InputsBwd[first]->DiffDstMemDesc, Device.engine, InputsBwd[first]->NeuronsD1.data()) }, { DNNL_ARG_ATTR_MULTIPLE_POST_OP(0) | DNNL_ARG_SRC_1, dnnl::memory(*InputsBwd[first]->DiffDstMemDesc, Device.engine, InputsBwd[first]->NeuronsD1.data()) } });
#endif
					Device.stream.wait();

					auto reductionMem = dnnl::memory(*InputsBwd[second]->DiffDstMemDesc, Device.engine);


#ifdef DNN_CACHE_PRIMITIVES
					bwd1->execute(Device.stream, std::unordered_map<int, dnnl::memory>{ { DNNL_ARG_SRC_0, dnnl::memory(*InputsBwd[first]->DiffDstMemDesc, Device.engine, InputsBwd[first]->NeuronsD1.data()) }, { DNNL_ARG_SRC_1, dnnl::memory(*DiffDstMemDesc, Device.engine, NeuronsD1.data()) }, { DNNL_ARG_DST, reductionMem }, { DNNL_ARG_ATTR_MULTIPLE_POST_OP(0) | DNNL_ARG_SRC_1, dnnl::memory(*InputsBwd[second]->DiffDstMemDesc, Device.engine, InputsBwd[second]->NeuronsD1.data()) }  });
#else
					dnnl::binary(*bwd1Desc).execute(Device.stream, std::unordered_map<int, dnnl::memory>{ { DNNL_ARG_SRC_0, dnnl::memory(*InputsBwd[first]->DiffDstMemDesc, Device.engine, InputsBwd[first]->NeuronsD1.data()) }, { DNNL_ARG_SRC_1, dnnl::memory(*DiffDstMemDesc, Device.engine, NeuronsD1.data()) }, { DNNL_ARG_DST, reductionMem }, { DNNL_ARG_ATTR_MULTIPLE_POST_OP(0) | DNNL_ARG_SRC_1, dnnl::memory(*InputsBwd[second]->DiffDstMemDesc, Device.engine, InputsBwd[second]->NeuronsD1.data()) }  });
#endif
					Device.stream.wait();

#ifdef DNN_CACHE_PRIMITIVES
					bwdReduction->execute(Device.stream, std::unordered_map<int, dnnl::memory>{ { DNNL_ARG_SRC, dnnl::memory(*DiffDstMemDesc, Device.engine, NeuronsD1.data()) }, { DNNL_ARG_DST, reductionMem } });

#else
					dnnl::reduction(*bwdReduction).execute(Device.stream, std::unordered_map<int, dnnl::memory>{ { DNNL_ARG_SRC, dnnl::memory(*DiffDstMemDesc, Device.engine, NeuronsD1.data()) }, { DNNL_ARG_DST, reductionMem } });
#endif
					Device.stream.wait();
				}
			}
			else
			{

			}
#ifdef DNN_LEAN
			ReleaseGradient();
#endif // DNN_LEAN
		}
		*/

#ifdef DNN_BUILD_TESTS
		void ForwardPropRef(const UInt64 batchSize, const bool training)
		{
			const auto plain = IsPlainFormat();
			const auto threads = batchSize == 1ull ? 1ull : GetThreads(batchSize, GetElementsCount(), FwdTrainingWeight);

			if (plain)
			{
				if (EqualChannels(Inputs))
				{
					if (EqualDimensions(Inputs))
					{
						for_i(batchSize, threads, [=](UInt64 n)
						{
							for (auto c = 0ull; c < C; c++)
								for (auto h = 0ull; h < H; h++)
									for (auto w = 0ull; w < W; w++)
									{
										const auto outputOffset = OffsetPlainMem(n, c, h, w);

										Neurons[outputOffset] = Inputs[first]->Neurons[outputOffset] * Inputs[second]->Neurons[outputOffset];
#ifndef DNN_LEAN
										if (training)
											NeuronsD1[outputOffset] = 0;
#endif
									}
						});
					}
					else
					{
						for_i(batchSize, threads,[=](UInt64 n)
						{
							for (auto c = 0ull; c < C; c++)
								for (auto h = 0ull; h < H; h++)
									for (auto w = 0ull; w < W; w++)
									{
										const auto outputOffset = OffsetPlainMem(n, c, h, w);
										const auto channelOffset = InputsBwd[second]->OffsetPlainMem(n, c, 0, 0);

										Neurons[outputOffset] = Inputs[first]->Neurons[outputOffset] * Inputs[second]->Neurons[channelOffset];
#ifndef DNN_LEAN
										if (training)
											NeuronsD1[outputOffset] = 0;
#endif
									}
						});
					}
				}
				else
				{
					if (EqualDimensions(Inputs))
					{
						for_i(batchSize, threads, [=](UInt64 n)
						{
							for (auto c = 0ull; c < C; c++)
								for (auto h = 0ull; h < H; h++)
									for (auto w = 0ull; w < W; w++)
									{
										const auto outputOffset = OffsetPlainMem(n, c, h, w);
										const auto channelOffset = Inputs[second]->OffsetPlainMem(n, 0, h, w);

										Neurons[outputOffset] = Inputs[first]->Neurons[outputOffset] * Inputs[second]->Neurons[channelOffset];
#ifndef DNN_LEAN
										if (training)
											NeuronsD1[outputOffset] = 0;
#endif
									}
						});
					}
					else if (IsScalarSecond())
					{
						for_i(batchSize, threads, [=](UInt64 n)
						{
							const auto channelOffset = Inputs[second]->OffsetPlainMem(n, 0, 0, 0);
							for (auto c = 0ull; c < C; c++)
								for (auto h = 0ull; h < H; h++)
									for (auto w = 0ull; w < W; w++)
									{
										const auto outputOffset = OffsetPlainMem(n, c, h, w);
					
										Neurons[outputOffset] = Inputs[first]->Neurons[outputOffset] * Inputs[second]->Neurons[channelOffset];
#ifndef DNN_LEAN
										if (training)
											NeuronsD1[outputOffset] = 0;
#endif
									}
						});
					}
					else
					{
						throw std::invalid_argument("Inputs have different dimensions in " + std::string(magic_enum::enum_name<LayerTypes>(LayerType)) + " layer " + Name);
					}
				}
			}
			else
			{
				if (EqualChannels(Inputs))
				{
					if (EqualDimensions(Inputs)) // same H and W
					{
						for_i(batchSize, threads, [=](UInt64 n)
						{
							for (auto c = 0ull; c < C; c++)
								for (auto h = 0ull; h < H; h++)
									for (auto w = 0ull; w < W; w++)
									{
										const auto outputOffset = OffsetPaddedMem(n, c, h, w);

										Neurons[outputOffset] = Inputs[first]->Neurons[outputOffset] * Inputs[second]->Neurons[outputOffset];
#ifndef DNN_LEAN
										if (training)
											NeuronsD1[outputOffset] = 0;
#endif
									}
						});
					}
					else
					{
						for_i(batchSize, threads, [=](UInt64 n)
						{
							for (auto c = 0ull; c < C; c++)
								for (auto h = 0ull; h < H; h++)
									for (auto w = 0ull; w < W; w++)
									{
										const auto outputOffset = OffsetPaddedMem(n, c, h, w);
										const auto channelOffset = Inputs[second]->OffsetPaddedMem(n, c, 0, 0);

										Neurons[outputOffset] = Inputs[first]->Neurons[outputOffset] * Inputs[second]->Neurons[channelOffset];
#ifndef DNN_LEAN
										if (training)
											NeuronsD1[outputOffset] = 0;
#endif
									}
						});
					}
				}
				else
				{
					if (EqualDimensions(Inputs))
					{
						for_i(batchSize, threads, [=](UInt64 n)
						{
							for (auto c = 0ull; c < C; c++)
								for (auto h = 0ull; h < H; h++)
									for (auto w = 0ull; w < W; w++)
									{
										const auto outputOffset = OffsetPaddedMem(n, c, h, w);
										const auto channelOffset = Inputs[second]->OffsetPaddedMem(n, 0, h, w);

										Neurons[outputOffset] = Inputs[first]->Neurons[outputOffset] * Inputs[second]->Neurons[channelOffset];
#ifndef DNN_LEAN
										if (training)
											NeuronsD1[outputOffset] = 0;
#endif
									}
						});
					}
					else if (IsScalarSecond())
					{
						for_i(batchSize, threads, [=](UInt64 n)
						{
							const auto channelOffset = Inputs[second]->OffsetPaddedMem(n, 0, 0, 0);
							for (auto c = 0ull; c < C; c++)
								for (auto h = 0ull; h < H; h++)
									for (auto w = 0ull; w < W; w++)
									{
										const auto outputOffset = OffsetPaddedMem(n, c, h, w);
					
										Neurons[outputOffset] = Inputs[first]->Neurons[outputOffset] * Inputs[second]->Neurons[channelOffset];
#ifndef DNN_LEAN
										if (training)
											NeuronsD1[outputOffset] = 0;
#endif
									}
						});
					}
					else
					{
						throw std::invalid_argument("Inputs have different dimensions in " + std::string(magic_enum::enum_name<LayerTypes>(LayerType)) + " layer " + Name);
					}
				}
			}
		}

		void BackwardPropRef(const UInt64 batchSize)
		{
#ifdef DNN_LEAN
			ZeroGradientMulti(batchSize);
#endif
			const auto plain = IsPlainFormat();
			const auto threads = batchSize == 1ull ? 1ull : GetThreads(batchSize, GetElementsCount(), BwdTrainingWeight);

			if (plain)
			{
				if (EqualChannels(Inputs))
				{
					if (EqualDimensions(Inputs))
					{
						for_i(batchSize, threads, [=](UInt64 n)
						{
							for (auto c = 0ull; c < C; c++)
								for (auto h = 0ull; h < H; h++)
									for (auto w = 0ull; w < W; w++)
									{
										const auto outputOffset = OffsetPlainMem(n, c, h, w);

										InputsBwd[first]->NeuronsD1[outputOffset] += NeuronsD1[outputOffset] * Inputs[second]->Neurons[outputOffset];
										InputsBwd[second]->NeuronsD1[outputOffset] += NeuronsD1[outputOffset] * Inputs[first]->Neurons[outputOffset];
									}
						});
					}
					else
					{
						for_i(batchSize, threads,[=](UInt64 n)
						{
							for (auto c = 0ull; c < C; c++)
								for (auto h = 0ull; h < H; h++)
									for (auto w = 0ull; w < W; w++)
									{
										const auto outputOffset = OffsetPlainMem(n, c, h, w);
										const auto channelOffset = InputsBwd[second]->OffsetPlainMem(n, c, 0, 0);

										InputsBwd[first]->NeuronsD1[outputOffset] += NeuronsD1[outputOffset] * Inputs[second]->Neurons[channelOffset];
										InputsBwd[second]->NeuronsD1[channelOffset] += NeuronsD1[outputOffset] * Inputs[first]->Neurons[outputOffset];
									}
						});
					}
				}
				else
				{
					if (EqualDimensions(Inputs))
					{
						for_i(batchSize, threads, [=](UInt64 n)
						{
							for (auto c = 0ull; c < C; c++)
								for (auto h = 0ull; h < H; h++)
									for (auto w = 0ull; w < W; w++)
									{
										const auto outputOffset = OffsetPlainMem(n, c, h, w);
										const auto channelOffset = InputsBwd[second]->OffsetPlainMem(n, 0, h, w);

										InputsBwd[first]->NeuronsD1[outputOffset] += NeuronsD1[outputOffset] * Inputs[second]->Neurons[channelOffset];
										InputsBwd[second]->NeuronsD1[channelOffset] += NeuronsD1[outputOffset] * Inputs[first]->Neurons[outputOffset];
									}
						});
					}
					else if (IsScalarSecond())
					{
						for_i(batchSize, threads, [=](UInt64 n)
						{
							const auto channelOffset = InputsBwd[second]->OffsetPlainMem(n, 0, 0, 0);
							const auto scalar = Inputs[second]->Neurons[channelOffset];
							auto sum = Float(0);
							for (auto c = 0ull; c < C; c++)
								for (auto h = 0ull; h < H; h++)
									for (auto w = 0ull; w < W; w++)
									{
										const auto outputOffset = OffsetPlainMem(n, c, h, w);
					
										InputsBwd[first]->NeuronsD1[outputOffset] += NeuronsD1[outputOffset] * scalar;
										sum += NeuronsD1[outputOffset] * Inputs[first]->Neurons[outputOffset];
									}
							InputsBwd[second]->NeuronsD1[channelOffset] += sum;
						});
					}
					else
					{
						throw std::invalid_argument("Inputs have different dimensions in " + std::string(magic_enum::enum_name<LayerTypes>(LayerType)) + " layer " + Name);
					}
				}
			}
			else
			{
				if (EqualChannels(Inputs))
				{
					if (EqualDimensions(Inputs)) // same H and W
					{
						for_i(batchSize, threads, [=](UInt64 n)
						{
							for (auto c = 0ull; c < C; c++)
								for (auto h = 0ull; h < H; h++)
									for (auto w = 0ull; w < W; w++)
									{
										const auto outputOffset = OffsetPaddedMem(n, c, h, w);

										InputsBwd[first]->NeuronsD1[outputOffset] += NeuronsD1[outputOffset] * Inputs[second]->Neurons[outputOffset];
										InputsBwd[second]->NeuronsD1[outputOffset] += NeuronsD1[outputOffset] * Inputs[first]->Neurons[outputOffset];
									}
						});
					}
					else
					{
						for_i(batchSize, threads, [=](UInt64 n)
						{
							for (auto c = 0ull; c < C; c++)
								for (auto h = 0ull; h < H; h++)
									for (auto w = 0ull; w < W; w++)
									{
										const auto outputOffset = OffsetPaddedMem(n, c, h, w);
										const auto channelOffset = InputsBwd[second]->OffsetPaddedMem(n, c, 0, 0);

										InputsBwd[first]->NeuronsD1[outputOffset] += NeuronsD1[outputOffset] * Inputs[second]->Neurons[channelOffset];
										InputsBwd[second]->NeuronsD1[channelOffset] += NeuronsD1[outputOffset] * Inputs[first]->Neurons[outputOffset];
									}
						});
					}
				}
				else
				{
					if (EqualDimensions(Inputs))
					{
						for_i(batchSize, threads, [=](UInt64 n)
						{
							for (auto c = 0ull; c < C; c++)
								for (auto h = 0ull; h < H; h++)
									for (auto w = 0ull; w < W; w++)
									{
										const auto outputOffset = OffsetPaddedMem(n, c, h, w);
										const auto channelOffset = InputsBwd[second]->OffsetPaddedMem(n, 0, h, w);

										InputsBwd[first]->NeuronsD1[outputOffset] += NeuronsD1[outputOffset] * Inputs[second]->Neurons[channelOffset];
										InputsBwd[second]->NeuronsD1[channelOffset] += NeuronsD1[outputOffset] * Inputs[first]->Neurons[outputOffset];
									}
						});
					}
					else if (IsScalarSecond())
					{
						for_i(batchSize, threads, [=](UInt64 n)
						{
							const auto channelOffset = InputsBwd[second]->OffsetPaddedMem(n, 0, 0, 0);
							const auto scalar = Inputs[second]->Neurons[channelOffset];
							auto sum = Float(0);
							for (auto c = 0ull; c < C; c++)
								for (auto h = 0ull; h < H; h++)
									for (auto w = 0ull; w < W; w++)
									{
										const auto outputOffset = OffsetPaddedMem(n, c, h, w);
					
										InputsBwd[first]->NeuronsD1[outputOffset] += NeuronsD1[outputOffset] * scalar;
										sum += NeuronsD1[outputOffset] * Inputs[first]->Neurons[outputOffset];
									}
							InputsBwd[second]->NeuronsD1[channelOffset] += sum;
						});
					}
					else
					{
						throw std::invalid_argument("Inputs have different dimensions in " + std::string(magic_enum::enum_name<LayerTypes>(LayerType)) + " layer " + Name);
					}
				}
			}
#ifdef DNN_LEAN
			ReleaseGradient();
#endif // DNN_LEAN
		}
#endif // DNN_BUILD_TESTS
	};
}
