#pragma once
#include "Layer.h"

namespace dnn
{
	class Average final : public Layer
	{
	private:
		std::unordered_map<int, dnnl::memory> fwdArgs;
		std::unique_ptr<dnnl::binary::primitive_desc> fwdDesc;
#ifdef DNN_CACHE_PRIMITIVES
		std::unique_ptr<dnnl::binary> fwd;
#endif
		dnnl::memory scaleFirst;
		dnnl::memory scaleSecond;
		bool IsScalarSecond() const noexcept
		{
			return Inputs[second]->C == 1 && Inputs[second]->H == 1 && Inputs[second]->W == 1;
		}

	public:
		const Byte first, second;
		
		Average(const dnn::Device& device, const dnnl::memory::format_tag format, const std::string& name, const std::vector<Layer*>& inputs) :
			Layer(device, format, name, LayerTypes::Average, 0, 0, inputs[GetFirst(inputs)]->C, inputs[GetFirst(inputs)]->D, inputs[GetFirst(inputs)]->H, inputs[GetFirst(inputs)]->W, 0, 0, 0, inputs),
			first(GetFirst(inputs)),
			second(GetSecond(inputs)),
			scaleFirst(dnnl::memory::desc::host_scalar(dnnl::memory::data_type::f32), Float(0.5)),
			scaleSecond(dnnl::memory::desc::host_scalar(dnnl::memory::data_type::f32), Float(0.5))
		{
			assert(Inputs.size() == 2);
			assert(Inputs[first]->D == Inputs[second]->D);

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

		UInt64 FanOut() const final override
		{
			return 1;
		}

		void InitializeDescriptors(const UInt64 batchSize) final override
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
					ChosenFormat = GetMemoryFormat(*Inputs[first]->DstMemDesc);
					if (ChosenFormat != GetMemoryFormat(*Inputs[first]->DiffDstMemDesc))
						throw std::invalid_argument("Src and Diff format are different in " + std::string(magic_enum::enum_name<LayerTypes>(LayerType)) + " layer " + Name);
				}
				else
					ChosenFormat = PlainFmt;

				DstMemDesc = std::make_unique<dnnl::memory::desc>(dnnl::memory::desc(dnnl::memory::dims({ dnnl::memory::dim(batchSize), dnnl::memory::dim(C), dnnl::memory::dim(H), dnnl::memory::dim(W) }), dnnl::memory::data_type::f32, ChosenFormat));
				DiffDstMemDesc = std::make_unique<dnnl::memory::desc>(dnnl::memory::desc(dnnl::memory::dims({ dnnl::memory::dim(batchSize), dnnl::memory::dim(C), dnnl::memory::dim(H), dnnl::memory::dim(W) }), dnnl::memory::data_type::f32, ChosenFormat));
			}
			
			dnnl::primitive_attr attr;
			attr.set_scales_mask(DNNL_ARG_SRC_0, 0);
			attr.set_scales_mask(DNNL_ARG_SRC_1, 0);

			fwdDesc = std::make_unique<dnnl::binary::primitive_desc>(dnnl::binary::primitive_desc(Device.engine, dnnl::algorithm::binary_add, *Inputs[first]->DstMemDesc, *Inputs[second]->DstMemDesc, *DstMemDesc, attr));

			DstMemDesc = std::make_unique<dnnl::memory::desc>(fwdDesc->dst_desc());
			DiffDstMemDesc = std::make_unique<dnnl::memory::desc>(fwdDesc->dst_desc());

            fwdArgs = std::unordered_map<int, dnnl::memory>{ { DNNL_ARG_SRC_0, dnnl::memory(*Inputs[first]->DstMemDesc, Device.engine, Inputs[first]->Neurons.data()) }, { DNNL_ARG_SRC_1, dnnl::memory(*Inputs[second]->DstMemDesc, Device.engine, Inputs[second]->Neurons.data()) }, { DNNL_ARG_DST, dnnl::memory(*DstMemDesc, Device.engine, Neurons.data()) }, { DNNL_ARG_ATTR_SCALES | DNNL_ARG_SRC_0, scaleFirst }, { DNNL_ARG_ATTR_SCALES | DNNL_ARG_SRC_1, scaleSecond } };

#ifdef DNN_CACHE_PRIMITIVES
			fwd = std::make_unique<dnnl::binary>(dnnl::binary(*fwdDesc));
#endif
		}

		void ForwardProp(const UInt64 batchSize, const bool training) final override
		{
			if (training)
			{
				const auto plain = IsPlainFormat();
				const auto size = GetElementsCount();
				const auto threads = batchSize == 1ull ? 1ull : GetThreads(batchSize, size, FwdTrainingWeight);
				const auto strideHW = HW() * VectorSize;
					
				if (plain)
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
										Neurons[hw] = (Inputs[first]->Neurons[hw] + Inputs[second]->Neurons[hw]) * Float(0.5);
#ifndef DNN_LEAN
										NeuronsD1[hw] = 0;
#endif	
									}
								}
							});
						}
						else
						{
							for_i(batchSize, threads,[=](UInt64 n)
							{
								for (auto c = 0ull; c < C; c++)
								{
									const auto outputOffset = OffsetPlainMem(n, c, 0, 0);
									const auto channelOffset = InputsBwd[second]->OffsetPlainMem(n, c, 0, 0);
									PRAGMA_OMP_SIMD()
									for (auto hw = outputOffset; hw < outputOffset + HW(); hw++)
									{
										Neurons[hw] = (Inputs[first]->Neurons[hw] + Inputs[second]->Neurons[channelOffset]) * Float(0.5);
#ifndef DNN_LEAN
										NeuronsD1[hw] = 0;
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
										Neurons[hw + outputOffset] = (Inputs[first]->Neurons[hw + outputOffset] + Inputs[second]->Neurons[hw + channelOffset]) * Float(0.5);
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
										Neurons[hw] = (Inputs[first]->Neurons[hw] + scalar) * Float(0.5);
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
				else
				{
					if (EqualChannels(Inputs))
					{
						if (EqualDimensions(Inputs)) // same H and W
						{
							for_i(batchSize, threads, [=](UInt64 n)
							{
								for (auto c = 0ull; c < PaddedC; c += VectorSize)
								{
									const auto outputOffset = OffsetPaddedMem(n, c, 0, 0);
									for (auto hw = outputOffset; hw < outputOffset + strideHW; hw += VectorSize)
									{
										((VecFloat().load_a(&Inputs[first]->Neurons[hw]) + VecFloat().load_a(&Inputs[second]->Neurons[hw])) * Float(0.5)).store_a(&Neurons[hw]);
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
										((VecFloat().load_a(&Inputs[first]->Neurons[hw]) + VecFloat().load_a(&Inputs[second]->Neurons[channelOffset])) * Float(0.5)).store_a(&Neurons[hw]);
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
										// the second input is broadcast over the channels, so its channel 0
										// value at this (h, w) position is broadcast to all VectorSize lanes
										((VecFloat().load_a(&Inputs[first]->Neurons[hw + outputOffset]) + VecFloat(Inputs[second]->Neurons[hw + channelOffset])) * Float(0.5)).store_a(&Neurons[hw + outputOffset]);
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
										((VecFloat().load_a(&Inputs[first]->Neurons[hw]) + VecFloat(Inputs[second]->Neurons[channelOffset])) * Float(0.5)).store_a(&Neurons[hw]);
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
			}
            else
            {
                fwdArgs = std::unordered_map<int, dnnl::memory>{ { DNNL_ARG_SRC_0, dnnl::memory(*Inputs[first]->DstMemDesc, Device.engine, Inputs[first]->Neurons.data()) }, { DNNL_ARG_SRC_1, dnnl::memory(*Inputs[second]->DstMemDesc, Device.engine, Inputs[second]->Neurons.data()) }, { DNNL_ARG_DST, dnnl::memory(*DstMemDesc, Device.engine, Neurons.data()) }, { DNNL_ARG_ATTR_SCALES | DNNL_ARG_SRC_0, scaleFirst }, { DNNL_ARG_ATTR_SCALES | DNNL_ARG_SRC_1, scaleSecond } };
#ifdef DNN_CACHE_PRIMITIVES
                fwd->execute(Device.stream, fwdArgs);
#else
                dnnl::binary(*fwdDesc).execute(Device.stream, fwdArgs);
#endif
                Device.stream.wait();
            }
        }

		void BackwardProp(const UInt64 batchSize) final override
		{
#ifdef DNN_LEAN
			ZeroGradientMulti(batchSize);
#endif

			const auto plain = IsPlainFormat();
			const auto size = GetElementsCount();
			const auto threads = batchSize == 1ull ? 1ull : GetThreads(batchSize, size, BwdTrainingWeight);
			const auto strideHW = HW() * VectorSize;
			
			if (EqualChannels(Inputs))
			{
				if (EqualDimensions(Inputs))
				{
					if (plain)
					{
						for_i(batchSize, threads, [=](UInt64 n)
						{
							for (auto c = 0ull; c < C; c++)
							{
								const auto outputOffset = OffsetPlainMem(n, c, 0, 0);
								PRAGMA_OMP_SIMD()
								for (auto hw = outputOffset; hw < outputOffset + HW(); hw++)
								{
									InputsBwd[first]->NeuronsD1[hw] += NeuronsD1[hw] * Float(0.5);
									InputsBwd[second]->NeuronsD1[hw] += NeuronsD1[hw] * Float(0.5);
								}
							}
						});
					}
					else
					{
						for_i(batchSize, threads, [=](UInt64 n)
						{
							VecFloat neuronsD1;
							for (auto c = 0ull; c < PaddedC; c += VectorSize)
							{
								const auto outputOffset = OffsetPaddedMem(n, c, 0, 0);
								for (auto hw = outputOffset; hw < outputOffset + strideHW; hw += VectorSize)
								{
									neuronsD1.load_a(&NeuronsD1[hw]);
									neuronsD1 = neuronsD1 * Float(0.5);
									(neuronsD1 + VecFloat().load_a(&InputsBwd[first]->NeuronsD1[hw])).store_a(&InputsBwd[first]->NeuronsD1[hw]);
									(neuronsD1 + VecFloat().load_a(&InputsBwd[second]->NeuronsD1[hw])).store_a(&InputsBwd[second]->NeuronsD1[hw]);
								}
							}
						});
					}
				}
				else
				{
					if (plain)
					{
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
									InputsBwd[first]->NeuronsD1[hw] += NeuronsD1[hw] * Float(0.5);
									sum += NeuronsD1[hw];
								}
								InputsBwd[second]->NeuronsD1[channelOffset] += sum * Float(0.5);
							}
						});
					}
					else
					{
						for_i(batchSize, threads, [=](UInt64 n)
						{
							VecFloat neuronsD1, sum;
							for (auto c = 0ull; c < PaddedC; c += VectorSize)
							{
								const auto outputOffset = OffsetPaddedMem(n, c, 0, 0);
								const auto channelOffset = InputsBwd[second]->OffsetPaddedMem(n, c, 0, 0);
								sum = VecFloat(Float(0));
								for (auto hw = outputOffset; hw < outputOffset + strideHW; hw += VectorSize)
								{
									neuronsD1.load_a(&NeuronsD1[hw]);
									neuronsD1 = neuronsD1 * Float(0.5);
									(neuronsD1 + VecFloat().load_a(&InputsBwd[first]->NeuronsD1[hw])).store_a(&InputsBwd[first]->NeuronsD1[hw]);
									sum += neuronsD1;
								}
								(VecFloat().load_a(&InputsBwd[second]->NeuronsD1[channelOffset]) + sum).store_a(&InputsBwd[second]->NeuronsD1[channelOffset]);
							}
						});
					}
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
							const auto CFull = (C / VectorSize) * VectorSize;
							VecFloat neuronsD1;
							// the second input is broadcast over the channels, so the gradients of all
							// the channels at a given (h, w) position are summed into its channel 0
							for (auto hw = 0ull; hw < strideHW; hw += VectorSize)
							{
								auto sum = VecFloat(0);
								auto tailSum = Float(0);
								for (auto c = 0ull; c < CFull; c += VectorSize)
								{
									const auto outputOffset = OffsetPaddedMem(n, c, 0, 0);
									neuronsD1.load_a(&NeuronsD1[hw + outputOffset]);
									neuronsD1 = neuronsD1 * Float(0.5);
									(VecFloat().load_a(&InputsBwd[first]->NeuronsD1[hw + outputOffset]) + neuronsD1).store_a(&InputsBwd[first]->NeuronsD1[hw + outputOffset]);
									sum += neuronsD1;
								}
								if (CFull < C)
								{
									const auto outputOffset = OffsetPaddedMem(n, CFull, 0, 0);
									neuronsD1.load_a(&NeuronsD1[hw + outputOffset]);
									neuronsD1 = neuronsD1 * Float(0.5);
									(VecFloat().load_a(&InputsBwd[first]->NeuronsD1[hw + outputOffset]) + neuronsD1).store_a(&InputsBwd[first]->NeuronsD1[hw + outputOffset]);
									for (auto k = 0ull; k < C - CFull; k++)
										tailSum += NeuronsD1[hw + outputOffset + k];
								}
								// sum already carries the 0.5 scale of the full channel groups, only the
								// tail channels still have to be scaled
								InputsBwd[second]->NeuronsD1[channelOffset + hw] += horizontal_add(sum) + tailSum * Float(0.5);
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
									InputsBwd[first]->NeuronsD1[hw + outputOffset] += NeuronsD1[hw + outputOffset] * Float(0.5);
									InputsBwd[second]->NeuronsD1[hw + channelOffset] += NeuronsD1[hw + outputOffset] * Float(0.5);
								}
							}
						});
				}
				else if (IsScalarSecond())
				{
					if (plain)
						for_i(batchSize, threads, [=](UInt64 n)
						{
							const auto channelOffset = InputsBwd[second]->OffsetPlainMem(n, 0, 0, 0);
							auto sum = Float(0);
							for (auto c = 0ull; c < C; c++)
							{
								const auto outputOffset = OffsetPlainMem(n, c, 0, 0);
								auto channelSum = Float(0);
								PRAGMA_OMP_SIMD(reduction(+:channelSum))
								for (auto hw = outputOffset; hw < outputOffset + HW(); hw++)
								{
									InputsBwd[first]->NeuronsD1[hw] += NeuronsD1[hw] * Float(0.5);
									channelSum += NeuronsD1[hw];
								}
								sum += channelSum;
							}
							InputsBwd[second]->NeuronsD1[channelOffset] += sum * Float(0.5);
						});
					else
						for_i(batchSize, threads, [=](UInt64 n)
						{
							const auto channelOffset = InputsBwd[second]->OffsetPaddedMem(n, 0, 0, 0);
							const auto CFull = (C / VectorSize) * VectorSize;
							VecFloat neuronsD1;
							auto sum = VecFloat(0);
							auto tailSum = Float(0);
							for (auto hw = 0ull; hw < strideHW; hw += VectorSize)
							{
								for (auto c = 0ull; c < CFull; c += VectorSize)
								{
									const auto outputOffset = OffsetPaddedMem(n, c, 0, 0);
									neuronsD1.load_a(&NeuronsD1[hw + outputOffset]);
									neuronsD1 = neuronsD1 * Float(0.5);
									(VecFloat().load_a(&InputsBwd[first]->NeuronsD1[hw + outputOffset]) + neuronsD1).store_a(&InputsBwd[first]->NeuronsD1[hw + outputOffset]);
									sum += neuronsD1;
								}
								if (CFull < C)
								{
									const auto outputOffset = OffsetPaddedMem(n, CFull, 0, 0);
									neuronsD1.load_a(&NeuronsD1[hw + outputOffset]);
									neuronsD1 = neuronsD1 * Float(0.5);
									(VecFloat().load_a(&InputsBwd[first]->NeuronsD1[hw + outputOffset]) + neuronsD1).store_a(&InputsBwd[first]->NeuronsD1[hw + outputOffset]);
									for (auto k = 0ull; k < C - CFull; k++)
										tailSum += NeuronsD1[hw + outputOffset + k];
								}
							}
							InputsBwd[second]->NeuronsD1[channelOffset] += horizontal_add(sum) + tailSum * Float(0.5);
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

										Neurons[outputOffset] = (Inputs[first]->Neurons[outputOffset] + Inputs[second]->Neurons[outputOffset]) * Float(0.5);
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
										const auto outputOffset = OffsetPlainMem(n, c, h, w);
										const auto channelOffset = Inputs[second]->OffsetPlainMem(n, c, 0, 0);

										Neurons[outputOffset] = (Inputs[first]->Neurons[outputOffset] + Inputs[second]->Neurons[channelOffset]) * Float(0.5);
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

										Neurons[outputOffset] = (Inputs[first]->Neurons[outputOffset] + Inputs[second]->Neurons[channelOffset]) * Float(0.5);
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
					
										Neurons[outputOffset] = (Inputs[first]->Neurons[outputOffset] + Inputs[second]->Neurons[channelOffset]) * Float(0.5);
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

										Neurons[outputOffset] = (Inputs[first]->Neurons[outputOffset] + Inputs[second]->Neurons[outputOffset]) * Float(0.5);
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

										Neurons[outputOffset] = (Inputs[first]->Neurons[outputOffset] + Inputs[second]->Neurons[channelOffset]) * Float(0.5);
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

										Neurons[outputOffset] = (Inputs[first]->Neurons[outputOffset] + Inputs[second]->Neurons[channelOffset]) * Float(0.5);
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
					
										Neurons[outputOffset] = (Inputs[first]->Neurons[outputOffset] + Inputs[second]->Neurons[channelOffset]) * Float(0.5);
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

										InputsBwd[first]->NeuronsD1[outputOffset] += NeuronsD1[outputOffset] * Float(0.5);
										InputsBwd[second]->NeuronsD1[outputOffset] += NeuronsD1[outputOffset] * Float(0.5);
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

										InputsBwd[first]->NeuronsD1[outputOffset] += NeuronsD1[outputOffset] * Float(0.5);
										InputsBwd[second]->NeuronsD1[channelOffset] += NeuronsD1[outputOffset] * Float(0.5);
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

										InputsBwd[first]->NeuronsD1[outputOffset] += NeuronsD1[outputOffset] * Float(0.5);
										InputsBwd[second]->NeuronsD1[channelOffset] += NeuronsD1[outputOffset] * Float(0.5);
									}
						});
					}
					else if (IsScalarSecond())
					{
						for_i(batchSize, threads, [=](UInt64 n)
						{
							const auto channelOffset = InputsBwd[second]->OffsetPlainMem(n, 0, 0, 0);
							auto sum = Float(0);
							for (auto c = 0ull; c < C; c++)
								for (auto h = 0ull; h < H; h++)
									for (auto w = 0ull; w < W; w++)
									{
										const auto outputOffset = OffsetPlainMem(n, c, h, w);
					
										InputsBwd[first]->NeuronsD1[outputOffset] += NeuronsD1[outputOffset] * Float(0.5);
										sum += NeuronsD1[outputOffset];
									}
							InputsBwd[second]->NeuronsD1[channelOffset] += sum * Float(0.5);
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

										InputsBwd[first]->NeuronsD1[outputOffset] += NeuronsD1[outputOffset] * Float(0.5);
										InputsBwd[second]->NeuronsD1[outputOffset] += NeuronsD1[outputOffset] * Float(0.5);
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

										InputsBwd[first]->NeuronsD1[outputOffset] += NeuronsD1[outputOffset] * Float(0.5);
										InputsBwd[second]->NeuronsD1[channelOffset] += NeuronsD1[outputOffset] * Float(0.5);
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

										InputsBwd[first]->NeuronsD1[outputOffset] += NeuronsD1[outputOffset] * Float(0.5);
										InputsBwd[second]->NeuronsD1[channelOffset] += NeuronsD1[outputOffset] * Float(0.5);
									}
						});
					}
					else if (IsScalarSecond())
					{
						for_i(batchSize, threads, [=](UInt64 n)
						{
							const auto channelOffset = InputsBwd[second]->OffsetPaddedMem(n, 0, 0, 0);
							auto sum = Float(0);
							for (auto c = 0ull; c < C; c++)
								for (auto h = 0ull; h < H; h++)
									for (auto w = 0ull; w < W; w++)
									{
										const auto outputOffset = OffsetPaddedMem(n, c, h, w);
					
										InputsBwd[first]->NeuronsD1[outputOffset] += NeuronsD1[outputOffset] * Float(0.5);
										sum += NeuronsD1[outputOffset];
									}
							InputsBwd[second]->NeuronsD1[channelOffset] += sum * Float(0.5);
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
