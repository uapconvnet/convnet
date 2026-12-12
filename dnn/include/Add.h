#pragma once
#include "Layer.h"
#include "Input.h"

namespace dnn
{
	class Add final : public Layer
	{
	private:
		std::unordered_map<int, dnnl::memory> fwdArgs;
		//std::unordered_map<int, dnnl::memory> bwdArgsFirst;
        //std::unordered_map<int, dnnl::memory> bwdArgsSecond;
		std::unique_ptr<dnnl::binary::primitive_desc> fwdDesc;
		//std::unique_ptr<dnnl::binary::primitive_desc> bwdDescFirst;
		//std::unique_ptr<dnnl::binary::primitive_desc> bwdDescSecond;
#ifdef DNN_CACHE_PRIMITIVES
		std::unique_ptr<dnnl::binary> fwd;
        //std::unique_ptr<dnnl::binary> bwdFirst;
        //std::unique_ptr<dnnl::binary> bwdSecond;
#endif
				
	public:
		const Byte first, second;
	
		Add(const dnn::Device& device, const dnnl::memory::format_tag format, const std::string& name, const std::vector<Layer*>& inputs) :
			Layer(device, format, name, LayerTypes::Add, 0, 0, inputs[GetFirst(inputs)]->C, inputs[GetFirst(inputs)]->D, inputs[GetFirst(inputs)]->H, inputs[GetFirst(inputs)]->W, 0, 0, 0, inputs),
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

		UInt64 FanOut() const final override 
		{
			return 1;
		}

		void InitializeDescriptors(const UInt64 batchSize) final override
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

			
			fwdDesc = std::make_unique<dnnl::binary::primitive_desc>(dnnl::binary::primitive_desc(Device.engine, dnnl::algorithm::binary_add, *Inputs[first]->DstMemDesc, *Inputs[second]->DstMemDesc, *DstMemDesc));

			DstMemDesc = std::make_unique<dnnl::memory::desc>(fwdDesc->dst_desc());
			DiffDstMemDesc = std::make_unique<dnnl::memory::desc>(fwdDesc->dst_desc());

            //bwdDescFirst = std::make_unique<dnnl::binary::primitive_desc>(dnnl::binary::primitive_desc(Device.engine, dnnl::algorithm::binary_add, *InputsBwd[first]->DiffDstMemDesc, *DiffDstMemDesc, *InputsBwd[first]->DiffDstMemDesc));
            //bwdDescSecond = std::make_unique<dnnl::binary::primitive_desc>(dnnl::binary::primitive_desc(Device.engine, dnnl::algorithm::binary_add, *InputsBwd[second]->DiffDstMemDesc, *DiffDstMemDesc, *InputsBwd[second]->DiffDstMemDesc));		
    
#ifdef DNN_CACHE_PRIMITIVES
			fwd = std::make_unique<dnnl::binary>(dnnl::binary(*fwdDesc));
            //bwdFirst = std::make_unique<dnnl::binary>(dnnl::binary(*bwdDescFirst));
            //bwdSecond = std::make_unique<dnnl::binary>(dnnl::binary(*bwdDescSecond));
#endif
		}

/*
		void ForwardProp(const UInt batchSize, const bool training) final override
		{
			fwdArgs = std::unordered_map<int, dnnl::memory>{ { DNNL_ARG_SRC_0, dnnl::memory(*Inputs[first]->DstMemDesc, Device.engine, Inputs[first]->Neurons.data()) }, { DNNL_ARG_SRC_1, dnnl::memory(*Inputs[second]->DstMemDesc, Device.engine, Inputs[second]->Neurons.data()) }, { DNNL_ARG_DST, dnnl::memory(*DstMemDesc, Device.engine, Neurons.data()) } };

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


        void BackwardProp([[maybe_unused]] const UInt batchSize) final override
        {
#ifdef DNN_LEAN
			ZeroGradientMulti(batchSize);
#endif

            const auto diffDestMem = dnnl::memory(*DiffDstMemDesc, Device.engine, NeuronsD1.data());
            
            auto firstDiffSrcMem = dnnl::memory(*InputsBwd[first]->DiffDstMemDesc, Device.engine, InputsBwd[first]->NeuronsD1.data());

            bwdArgsFirst = std::unordered_map<int, dnnl::memory>{ { DNNL_ARG_SRC_0, firstDiffSrcMem }, { DNNL_ARG_SRC_1, diffDestMem }, { DNNL_ARG_DST, firstDiffSrcMem } };

            #ifdef DNN_CACHE_PRIMITIVES
				bwdFirst->execute(Device.stream, bwdArgsFirst);
            #else
                dnnl::binary(*bwdDescFirst).execute(Device.stream, bwdArgsFirst);
            #endif
			Device.stream.wait();

            
            auto secondDiffSrcMem = dnnl::memory(*InputsBwd[second]->DiffDstMemDesc, Device.engine, InputsBwd[second]->NeuronsD1.data());

            bwdArgsSecond = std::unordered_map<int, dnnl::memory>{ { DNNL_ARG_SRC_0, secondDiffSrcMem }, { DNNL_ARG_SRC_1, diffDestMem }, { DNNL_ARG_DST, secondDiffSrcMem } };
		
            #ifdef DNN_CACHE_PRIMITIVES
				bwdSecond->execute(Device.stream, bwdArgsSecond);
            #else
                dnnl::binary(*bwdDescSecond).execute(Device.stream, bwdArgsSecond);
            #endif
			Device.stream.wait();

#ifdef DNN_LEAN
			ReleaseGradient();
#endif // DNN_LEAN
        }
*/


		void ForwardProp(const UInt64 batchSize, const bool training) final override
		{
			if (training)
			{
				const auto plain = IsPlainFormat();
				const auto size = GetElementsCount();
				const auto threads = batchSize == 1ull ? 1ull : GetThreads(batchSize * size, FwdTrainingWeight);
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
										Neurons[hw] = Inputs[first]->Neurons[hw] + Inputs[second]->Neurons[hw];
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
										Neurons[hw] = Inputs[first]->Neurons[hw] + Inputs[second]->Neurons[channelOffset];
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
										Neurons[hw + outputOffset] = Inputs[first]->Neurons[hw + outputOffset] + Inputs[second]->Neurons[hw + channelOffset];
#ifndef DNN_LEAN
										NeuronsD1[hw + outputOffset] = 0;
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
										(VecFloat().load_a(&Inputs[first]->Neurons[hw]) + VecFloat().load_a(&Inputs[second]->Neurons[hw])).store_a(&Neurons[hw]);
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
										(VecFloat().load_a(&Inputs[first]->Neurons[hw]) + VecFloat().load_a(&Inputs[second]->Neurons[channelOffset])).store_a(&Neurons[hw]);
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
										(VecFloat().load_a(&Inputs[first]->Neurons[hw + outputOffset]) + Inputs[second]->Neurons[hw + channelOffset]).store_a(&Neurons[hw + outputOffset]);
#ifndef DNN_LEAN
										VecZero.store_nt(&NeuronsD1[hw + outputOffset]);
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
                fwdArgs = std::unordered_map<int, dnnl::memory>{ { DNNL_ARG_SRC_0, dnnl::memory(*Inputs[first]->DstMemDesc, Device.engine, Inputs[first]->Neurons.data()) }, { DNNL_ARG_SRC_1, dnnl::memory(*Inputs[second]->DstMemDesc, Device.engine, Inputs[second]->Neurons.data()) }, { DNNL_ARG_DST, dnnl::memory(*DstMemDesc, Device.engine, Neurons.data()) } };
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
			const auto threads = batchSize == 1ull ? 1ull : GetThreads(batchSize * size, BwdTrainingWeight);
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
									InputsBwd[first]->NeuronsD1[hw] += NeuronsD1[hw];
									InputsBwd[second]->NeuronsD1[hw] += NeuronsD1[hw];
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
									InputsBwd[first]->NeuronsD1[hw] += NeuronsD1[hw];
									sum += NeuronsD1[hw];
								}
								InputsBwd[second]->NeuronsD1[channelOffset] += sum;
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
									(VecFloat().load_a(&InputsBwd[first]->NeuronsD1[hw + outputOffset]) + neuronsD1).store_a(&InputsBwd[first]->NeuronsD1[hw + outputOffset]);
									sum += neuronsD1;
								}
								if (CFull < C)
								{
									const auto outputOffset = OffsetPaddedMem(n, CFull, 0, 0);
									neuronsD1.load_a(&NeuronsD1[hw + outputOffset]);
									(VecFloat().load_a(&InputsBwd[first]->NeuronsD1[hw + outputOffset]) + neuronsD1).store_a(&InputsBwd[first]->NeuronsD1[hw + outputOffset]);
									for (auto k = 0ull; k < C - CFull; k++)
										tailSum += NeuronsD1[hw + outputOffset + k];
								}
								InputsBwd[second]->NeuronsD1[channelOffset + hw] += horizontal_add(sum) + tailSum;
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
									InputsBwd[first]->NeuronsD1[hw + outputOffset] += NeuronsD1[hw + outputOffset];
									InputsBwd[second]->NeuronsD1[hw + channelOffset] += NeuronsD1[hw + outputOffset];
								}
							}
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


        void ForwardPropRef(const UInt64 batchSize, const bool training)
		{
			const auto plain = IsPlainFormat();
			const auto threads = batchSize == 1ull ? 1ull : GetThreads(batchSize * GetElementsCount(), FwdTrainingWeight);
					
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
									
                                        Neurons[outputOffset] = Inputs[first]->Neurons[outputOffset] + Inputs[second]->Neurons[outputOffset];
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

                                        Neurons[outputOffset] = Inputs[first]->Neurons[outputOffset] + Inputs[second]->Neurons[channelOffset];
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

                                        Neurons[outputOffset] = Inputs[first]->Neurons[outputOffset] + Inputs[second]->Neurons[channelOffset];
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
                                            
                                        Neurons[outputOffset] = Inputs[first]->Neurons[outputOffset] + Inputs[second]->Neurons[outputOffset];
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
                                            
                                        Neurons[outputOffset] = Inputs[first]->Neurons[outputOffset] + Inputs[second]->Neurons[channelOffset];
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
                                            
                                        Neurons[outputOffset] = Inputs[first]->Neurons[outputOffset] + Inputs[second]->Neurons[channelOffset];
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
			const auto threads = batchSize == 1ull ? 1ull : GetThreads(batchSize * GetElementsCount(), BwdTrainingWeight);
					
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
									
                                        InputsBwd[first]->NeuronsD1[outputOffset] += NeuronsD1[outputOffset];
                                        InputsBwd[second]->NeuronsD1[outputOffset] += NeuronsD1[outputOffset];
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

                                        InputsBwd[first]->NeuronsD1[outputOffset] += NeuronsD1[outputOffset];
                                        InputsBwd[second]->NeuronsD1[channelOffset] += NeuronsD1[outputOffset];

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

                                        InputsBwd[first]->NeuronsD1[outputOffset] += NeuronsD1[outputOffset];
                                        InputsBwd[second]->NeuronsD1[channelOffset] += NeuronsD1[outputOffset];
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
                                            
                                        InputsBwd[first]->NeuronsD1[outputOffset] += NeuronsD1[outputOffset];
                                        InputsBwd[second]->NeuronsD1[outputOffset] += NeuronsD1[outputOffset];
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
                                            
                                        InputsBwd[first]->NeuronsD1[outputOffset] += NeuronsD1[outputOffset];
                                        InputsBwd[second]->NeuronsD1[channelOffset] += NeuronsD1[outputOffset];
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
                                            
                                        InputsBwd[first]->NeuronsD1[outputOffset] += NeuronsD1[outputOffset];
                                        InputsBwd[second]->NeuronsD1[channelOffset] += NeuronsD1[outputOffset];
                                    }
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

		// --------------------------------------------------------------------------------------------
		// Test() - standalone correctness test for the optimized ForwardProp / BackwardProp against
		//          the ForwardPropRef / BackwardPropRef reference implementations.
		//
		// The test builds its own Input + Add layers on a local CPU engine and sweeps over:
		//   - the broadcast configurations of the second input:
		//       equal C and equal H,W      (no broadcast)
		//       equal C, H=W=1             (spatial broadcast)
		//       C=1, equal H,W             (channel broadcast)
		//       C=1, H=W=1                 (both; once with a 1x1 first input so that EqualDimensions
		//                                  holds, and once with a larger first input where both the
		//                                  optimized and the reference pass throw)
		//   - plain (nchw) and blocked (nChw8c/nChw16c) memory layouts
		//   - C values that are and are not multiples of VectorSize
		//   - batch size 1 (single thread) and batch size 3 (multi thread)
		//
		// Every buffer is filled with deterministic pseudo-random values over its logical (non padded)
		// slots, the optimized and the reference pass are run on identical state and the results are
		// compared over the logical slots. A configuration where only one of the two implementations
		// throws is reported as a failure; a configuration where both throw is reported as "skip".
		//
		// Returns true when every configuration matches.
		// --------------------------------------------------------------------------------------------
		static bool Test()
		{
			auto ok = true;
			auto failed = 0ull;
			auto tested = 0ull;
			auto batchSize = 0ull;
			std::string label;

			auto report = [&](const std::string& msg)
			{
				std::cout << std::string("  [FAIL] ") << label << std::string("  ") << msg << std::endl;
				ok = false;
				failed++;
			};

			auto skipped = [&](const std::string& msg)
			{
				std::cout << std::string("  [SKIP] ") << label << std::string("  ") << msg << std::endl;
			};

			// deterministic pseudo-random values in [-1, 1)
			auto SplitMix = [](const UInt64 x) NOEXCEPT
			{
				auto z = x + 0x9e3779b97f4a7c15ull;
				z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
				z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
				return z ^ (z >> 31);
			};

			auto TestValue = [&](const UInt64 seed, const UInt64 n, const UInt64 c, const UInt64 h, const UInt64 w) NOEXCEPT
			{
				const auto x = SplitMix((seed << 32) ^ (n * 0x9e3779b97f4a7c15ull) ^ (c * 0xc2b2ae3d27d4eb4full) ^ (h * 0x165667b19e3779f9ull) ^ w);
				return Float((x >> 11) / 9007199254740992.0) * Float(2.0) - Float(1.0);
			};

			const auto sentinel = Float(1000000.0);

			auto FillSentinel = [&](FloatArray& buffer)
			{
				for (auto i = 0ull; i < buffer.size(); i++)
					buffer[i] = sentinel;
			};

			// zeroes the padded slots and fills the logical (non padded) slots of a layer buffer
			auto FillLayerBuffer = [&](Layer& layer, FloatArray& buffer, const UInt64 seed)
			{
				const auto plain = layer.IsPlainFormat();
				const auto elements = plain ? layer.CDHW() : layer.PaddedCDHW();
				fast_memzero(buffer.data(), elements * batchSize * sizeof(Float));

				for (auto n = 0ull; n < batchSize; n++)
					for (auto c = 0ull; c < layer.C; c++)
						for (auto h = 0ull; h < layer.H; h++)
							for (auto w = 0ull; w < layer.W; w++)
								buffer[plain ? layer.OffsetPlainMem(n, c, h, w) : layer.OffsetPaddedMem(n, c, h, w)] = TestValue(seed, n, c, h, w);
			};

			// collects the logical (non padded) slots of a layer buffer in (n, c, h, w) order
			auto Collect = [&](const Layer& layer, const FloatArray& buffer, std::vector<Float>& values)
			{
				const auto plain = layer.IsPlainFormat();
				for (auto n = 0ull; n < batchSize; n++)
					for (auto c = 0ull; c < layer.C; c++)
						for (auto h = 0ull; h < layer.H; h++)
							for (auto w = 0ull; w < layer.W; w++)
								values.push_back(buffer[plain ? layer.OffsetPlainMem(n, c, h, w) : layer.OffsetPaddedMem(n, c, h, w)]);
			};

			auto Compare = [&](const std::vector<Float>& opt, const std::vector<Float>& ref, const std::string& what)
			{
				const auto tol = Float(1e-3);
				for (auto i = 0ull; i < opt.size(); i++)
				{
					const auto diff = opt[i] - ref[i];
					if (diff > tol || diff < -tol)
					{
						report(what + std::string(": element ") + std::to_string(i) + std::string(", optimized = ") + std::to_string(opt[i]) + std::string(", reference = ") + std::to_string(ref[i]));
						return;
					}
				}
			};

			struct Config
			{
				UInt64 C1, H1, W1, C2, H2, W2;
			};

			const std::vector<Config> configs =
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

			const std::vector<UInt64> batchSizes = { 1ull, 3ull };

			const dnnl::engine engine(dnnl::engine::kind::cpu, 0);
			dnnl::stream stream(engine);
			const dnn::Device device(engine, stream);

			for (auto f = 0; f < 2; f++)
			{
				const auto blocked = f == 1;

				for (auto ci = 0ull; ci < configs.size(); ci++)
				{
					const auto& cfg = configs[ci];

					for (auto bi = 0ull; bi < batchSizes.size(); bi++)
					{
						batchSize = batchSizes[bi];
						const auto seed = (f * 8ull + ci) * 2ull + bi;
						const auto fmt = blocked ? dnnl::memory::format_tag::any : PlainFmt;

						label = std::string((blocked ? "blocked" : "plain  ") + std::string(" C:") + std::to_string(cfg.C1) + std::string("x") + std::to_string(cfg.H1) + std::string("x") + std::to_string(cfg.W1) + std::string("  +  C:") + std::to_string(cfg.C2) + std::string("x") + std::to_string(cfg.H2) + std::string("x") + std::to_string(cfg.W2) + std::string("  N:") + std::to_string(batchSize));

						const auto failedBefore = failed;
						tested++;

						Input inFirst(device, fmt, "first", cfg.C1, 1ull, cfg.H1, cfg.W1);
						Input inSecond(device, fmt, "second", cfg.C2, 1ull, cfg.H2, cfg.W2);

						inFirst.SetBatchSize(batchSize);
						inSecond.SetBatchSize(batchSize);

						if (blocked)
						{
							inFirst.DstMemDesc = std::make_unique<dnnl::memory::desc>(dnnl::memory::desc(dnnl::memory::dims({ dnnl::memory::dim(batchSize), dnnl::memory::dim(cfg.C1), dnnl::memory::dim(cfg.H1), dnnl::memory::dim(cfg.W1) }), dnnl::memory::data_type::f32, BlockedFmt));
							inFirst.DiffDstMemDesc = std::make_unique<dnnl::memory::desc>(*inFirst.DstMemDesc);
							inSecond.DstMemDesc = std::make_unique<dnnl::memory::desc>(dnnl::memory::desc(dnnl::memory::dims({ dnnl::memory::dim(batchSize), dnnl::memory::dim(cfg.C2), dnnl::memory::dim(cfg.H2), dnnl::memory::dim(cfg.W2) }), dnnl::memory::data_type::f32, BlockedFmt));
							inSecond.DiffDstMemDesc = std::make_unique<dnnl::memory::desc>(*inSecond.DstMemDesc);
						}

						Add add(device, fmt, "add", { &inFirst, &inSecond });
						add.SetBatchSize(batchSize);

						// every buffer used by the passes is allocated (no-op when already allocated).
						// VectorSize extra channels are allocated as slack so that stray vectorized
						// tail writes can never corrupt the heap
						inFirst.Neurons.resize(batchSize, cfg.C1 + VectorSize, cfg.H1, cfg.W1, dnnl::memory::data_type::f32, BlockedFmt, engine);
						inFirst.NeuronsD1.resize(batchSize, cfg.C1 + VectorSize, cfg.H1, cfg.W1, dnnl::memory::data_type::f32, BlockedFmt, engine);
						inSecond.Neurons.resize(batchSize, cfg.C2 + VectorSize, cfg.H2, cfg.W2, dnnl::memory::data_type::f32, BlockedFmt, engine);
						inSecond.NeuronsD1.resize(batchSize, cfg.C2 + VectorSize, cfg.H2, cfg.W2, dnnl::memory::data_type::f32, BlockedFmt, engine);
						add.Neurons.resize(batchSize, add.C1 + VectorSize, add.H1, add.W1, dnnl::memory::data_type::f32, BlockedFmt, engine);
						add.NeuronsD1.resize(batchSize, add.C1 + VectorSize, add.H1, add.W1, dnnl::memory::data_type::f32, BlockedFmt, engine);

						// ---- forward: optimized (training) vs reference ----
						FillLayerBuffer(inFirst, inFirst.Neurons, 100000ull + seed);
						FillLayerBuffer(inSecond, inSecond.Neurons, 200000ull + seed);
						FillSentinel(add.Neurons);
						FillLayerBuffer(add, add.NeuronsD1, 300000ull + seed);	// non-zero, the training forward must zero it

						auto fwdOptThrows = false;
						auto fwdRefThrows = false;

						try
						{
							add.ForwardProp(batchSize, true);
						}
						catch (const std::exception&)
						{
							fwdOptThrows = true;
						}

						std::vector<Float> fwdOpt;
						if (!fwdOptThrows)
						{
							Collect(add, add.Neurons, fwdOpt);

#ifndef DNN_LEAN
							std::vector<Float> grads;
							Collect(add, add.NeuronsD1, grads);
							for (const auto v : grads)
								if (v != Float(0))
								{
									report(std::string("forward (training): NeuronsD1 not zeroed"));
									break;
								}
#endif
						}

						FillSentinel(add.Neurons);

						try
						{
							add.ForwardPropRef(batchSize, true);
						}
						catch (const std::exception&)
						{
							fwdRefThrows = true;
						}

						std::vector<Float> fwdRef;
						if (!fwdRefThrows)
							Collect(add, add.Neurons, fwdRef);

						if (fwdOptThrows && fwdRefThrows)
							skipped(std::string("forward (training): both implementations threw"));
						else if (fwdOptThrows != fwdRefThrows)
							report(std::string("forward (training): throw mismatch, optimized threw = ") + (fwdOptThrows ? std::string("true") : std::string("false")) + std::string(", reference threw = ") + (fwdRefThrows ? std::string("true") : std::string("false")));
						else
							Compare(fwdOpt, fwdRef, std::string("forward (training)"));

						// ---- forward: optimized (inference, oneDNN) vs reference ----
						FillLayerBuffer(inFirst, inFirst.Neurons, 100000ull + seed);
						FillLayerBuffer(inSecond, inSecond.Neurons, 200000ull + seed);
						FillSentinel(add.Neurons);

						auto fwdInferRefThrows = false;

						try
						{
							add.ForwardPropRef(batchSize, true);
						}
						catch (const std::exception&)
						{
							fwdInferRefThrows = true;
						}

						if (fwdInferRefThrows)
							skipped(std::string("forward (inference): the reference does not support this broadcast configuration"));
						else
						{
							std::vector<Float> inferRef;
							Collect(add, add.Neurons, inferRef);

							FillSentinel(add.Neurons);

							auto fwdInferThrows = false;

							try
							{
								add.ForwardProp(batchSize, false);
							}
							catch (const std::exception&)
							{
								fwdInferThrows = true;
							}

							if (fwdInferThrows)
								report(std::string("forward (inference): throw mismatch, optimized threw = true, reference threw = false"));
							else
							{
								std::vector<Float> inferOpt;
								Collect(add, add.Neurons, inferOpt);
								Compare(inferOpt, inferRef, std::string("forward (inference)"));
							}
						}

						// ---- backward: optimized vs reference ----
						auto PrepareBackward = [&]()
						{
							add.NeuronsD1.resize(batchSize, add.C1 + VectorSize, add.H1, add.W1, dnnl::memory::data_type::f32, BlockedFmt, engine);
							FillLayerBuffer(add, add.NeuronsD1, 400000ull + seed);

							inFirst.NeuronsD1.resize(batchSize, cfg.C1 + VectorSize, cfg.H1, cfg.W1, dnnl::memory::data_type::f32, BlockedFmt, engine);
							inSecond.NeuronsD1.resize(batchSize, cfg.C2 + VectorSize, cfg.H2, cfg.W2, dnnl::memory::data_type::f32, BlockedFmt, engine);
							FillLayerBuffer(inFirst, inFirst.NeuronsD1, 500000ull + seed);
							FillLayerBuffer(inSecond, inSecond.NeuronsD1, 600000ull + seed);
						};

						auto bwdOptThrows = false;
						auto bwdRefThrows = false;

						std::vector<Float> inFirstBwdOpt, inFirstBwdRef, inSecondBwdOpt, inSecondBwdRef;

						PrepareBackward();

						try
						{
							add.BackwardProp(batchSize);
						}
						catch (const std::exception&)
						{
							bwdOptThrows = true;
						}

						if (!bwdOptThrows)
						{
							Collect(inFirst, inFirst.NeuronsD1, inFirstBwdOpt);
							Collect(inSecond, inSecond.NeuronsD1, inSecondBwdOpt);
						}

						PrepareBackward();

						try
						{
							add.BackwardPropRef(batchSize);
						}
						catch (const std::exception&)
						{
							bwdRefThrows = true;
						}

						if (!bwdRefThrows)
						{
							Collect(inFirst, inFirst.NeuronsD1, inFirstBwdRef);
							Collect(inSecond, inSecond.NeuronsD1, inSecondBwdRef);
						}

						if (bwdOptThrows && bwdRefThrows)
							skipped(std::string("backward: both implementations threw"));
						else if (bwdOptThrows != bwdRefThrows)
							report(std::string("backward: throw mismatch, optimized threw = ") + (bwdOptThrows ? std::string("true") : std::string("false")) + std::string(", reference threw = ") + (bwdRefThrows ? std::string("true") : std::string("false")));
						else
						{
							Compare(inFirstBwdOpt, inFirstBwdRef, std::string("backward: first input gradients"));
							Compare(inSecondBwdOpt, inSecondBwdRef, std::string("backward: second input gradients"));
						}

						std::cout << label << std::string(" ... ") << (failed == failedBefore ? std::string("ok") : std::string("FAILED")) << std::endl;
					}
				}
			}

			std::cout << std::endl << std::string("Add::Test: ") << std::to_string(tested) << std::string(" configurations, ") << std::to_string(failed) << std::string(" failures, ") << (ok ? std::string("PASSED") : std::string("FAILED")) << std::endl;

			return ok;
		}
	};
}
