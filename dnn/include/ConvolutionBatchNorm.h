#pragma once
#include "Layer.h"

namespace dnn
{
	class ConvolutionBatchNorm final : public Layer
	{
	private:
		std::unique_ptr<dnnl::convolution_forward::primitive_desc> convFwdDesc;
		std::unique_ptr<dnnl::batch_normalization_forward::primitive_desc> bnFwdInferenceDesc;
		std::unique_ptr<dnnl::batch_normalization_forward::primitive_desc> bnFwdTrainingDesc;
		std::unique_ptr<dnnl::convolution_backward_weights::primitive_desc> convBwdWeightsDesc;
		std::unique_ptr<dnnl::batch_normalization_backward::primitive_desc> bwdDesc;
		std::unique_ptr<dnnl::binary::primitive_desc> bwdAddDesc;

#ifdef DNN_CACHE_PRIMITIVES
		std::unique_ptr<dnnl::convolution_forward> convFwd;
		std::unique_ptr<dnnl::batch_normalization_forward> bnFwdInference;
		std::unique_ptr<dnnl::batch_normalization_forward> bnFwdTraining;
		std::unique_ptr<dnnl::convolution_backward_weights> convBwdWeights;
		std::unique_ptr<dnnl::batch_normalization_backward> bwd;
		std::unique_ptr<dnnl::binary> bwdAdd;
#endif

		bool reorderConvFwdSrc;
		bool reorderBnFwdInferenceSrc;
		bool reorderBnFwdTrainingSrc;
		bool reorderBwdWeightsSrc;
		bool reorderBwdWeightsDiff;
		bool reorderBwdWeightsDiffWeights;
		bool reorderBwdDiffSrc;
		bool reorderBwdDiffDst;

	public:
		const UInt Groups;
		const UInt KernelH;
		const UInt KernelW;
		const UInt StrideH;
		const UInt StrideW;
		const UInt DilationH;
		const UInt DilationW;
		const UInt DilationKernelH;
		const UInt DilationKernelW;
		const dnnl::memory::dims Strides;
		const dnnl::memory::dims Dilates;
		const dnnl::memory::dims Padding;

		const Float Eps;
		const Float Momentum;
		const Float OneMinusMomentum;
		FloatVector Mean;
		FloatVector RunningMean;
		FloatVector Variance;
		FloatVector RunningVariance;
		FloatVector InvStdDev;

		ConvolutionBatchNorm(const dnn::Device& device, const dnnl::memory::format_tag format, const std::string& name, const std::vector<Layer*>& inputs, const UInt c, const UInt kernelH, const UInt kernelW, const UInt strideH, const UInt strideW, const UInt dilationH, const UInt dilationW, const UInt padH, const UInt padW, const UInt groups, const bool hasBias, const bool scaling = true, const Float momentum = Float(0.995), const Float eps = Float(1e-4)) :
			Layer(device, format, name, LayerTypes::ConvolutionBatchNorm, (groups > 1 ? groups * (inputs[0]->C / groups) * (c / groups) * kernelH * kernelW : c * inputs[0]->C * kernelH * kernelW), c, c, inputs[0]->D, (((inputs[0]->H - (1 + (kernelH - 1) * dilationH)) + (padH * 2)) / strideH) + 1, (((inputs[0]->W - (1 + (kernelW - 1) * dilationW)) + (padW * 2)) / strideW) + 1, 0, padH, padW, inputs, hasBias, scaling),
			Groups(groups),
			KernelH(kernelH),
			KernelW(kernelW),
			StrideH(strideH),
			StrideW(strideW),
			DilationH(dilationH),
			DilationW(dilationW),
			DilationKernelH(1 + (kernelH - 1) * dilationH),
			DilationKernelW(1 + (kernelW - 1) * dilationW),
			Strides(dnnl::memory::dims({ dnnl::memory::dim(strideH) , dnnl::memory::dim(strideW) })),
			Dilates(dnnl::memory::dims({ dnnl::memory::dim(dilationH - 1), dnnl::memory::dim(dilationW - 1) })),
			Padding(dnnl::memory::dims({ dnnl::memory::dim(padH), dnnl::memory::dim(padW) })),
			Eps(eps),
			Momentum(momentum),
			OneMinusMomentum(Float(1) - momentum),
			Mean(FloatVector(PaddedC, Float(0))),
			RunningMean(FloatVector(PaddedC, Float(0))),
			Variance(FloatVector(PaddedC, Float(1))),
			RunningVariance(FloatVector(PaddedC, Float(1))),
			InvStdDev(FloatVector(PaddedC)),
			reorderConvFwdSrc(false),
			reorderBnFwdInferenceSrc(false),
			reorderBnFwdTrainingSrc(false),
			reorderBwdWeightsSrc(false),
			reorderBwdWeightsDiff(false),
			reorderBwdWeightsDiffWeights(false),
			reorderBwdDiffSrc(false),
			reorderBwdDiffDst(false)
		{
			assert(Inputs.size() == 1);

			if (Groups > 1)
			{
				PersistWeightsMemDesc = std::make_unique<dnnl::memory::desc>(dnnl::memory::desc(dnnl::memory::dims({ dnnl::memory::dim(Groups), dnnl::memory::dim(C / Groups), dnnl::memory::dim(InputLayer->C / Groups), dnnl::memory::dim(KernelH), dnnl::memory::dim(KernelW) }), dnnl::memory::data_type::f32, dnnl::memory::format_tag::goihw));
				WeightsMemDesc = std::make_unique<dnnl::memory::desc>(dnnl::memory::desc(dnnl::memory::dims({ dnnl::memory::dim(Groups), dnnl::memory::dim(C / Groups), dnnl::memory::dim(InputLayer->C / Groups), dnnl::memory::dim(KernelH), dnnl::memory::dim(KernelW) }), dnnl::memory::data_type::f32, dnnl::memory::format_tag::goihw));
			}
			else
			{
				PersistWeightsMemDesc = std::make_unique<dnnl::memory::desc>(dnnl::memory::desc(dnnl::memory::dims({ dnnl::memory::dim(C), dnnl::memory::dim(InputLayer->C), dnnl::memory::dim(KernelH), dnnl::memory::dim(KernelW) }), dnnl::memory::data_type::f32, dnnl::memory::format_tag::oihw));
				WeightsMemDesc = std::make_unique<dnnl::memory::desc>(dnnl::memory::desc(dnnl::memory::dims({ dnnl::memory::dim(C), dnnl::memory::dim(InputLayer->C), dnnl::memory::dim(KernelH), dnnl::memory::dim(KernelW) }), dnnl::memory::data_type::f32, dnnl::memory::format_tag::oihw));
			}

			if (HasBias)
			{
				auto biasDesc = std::make_unique<dnnl::memory::desc>(dnnl::memory::desc(dnnl::memory::dims({ dnnl::memory::dim(C) }), dnnl::memory::data_type::f32, dnnl::memory::format_tag::a));
				WeightsMemDesc = std::make_unique<dnnl::memory::desc>(*biasDesc); // Reuse for biases storage
			}

			DstMemDesc = nullptr;
			DiffDstMemDesc = nullptr;
		}

		void UpdateResolution() final override
		{
			H = (((InputLayer->H - DilationKernelH) + (PadH * 2)) / StrideH) + 1;
			W = (((InputLayer->W - DilationKernelW) + (PadW * 2)) / StrideW) + 1;
		}

		std::string GetDescription() const final override
		{
			auto description = GetDescriptionHeader();

			if (Groups > 1)
				description.append(nwl + std::string(" Groups:     ") + tab + std::to_string(Groups));
			if (DilationH == 1 && DilationW == 1)
				description.append(nwl + std::string(" Kernel:     ") + tab + std::to_string(KernelH) + std::string("x") + std::to_string(KernelW));
			else
			{
				description.append(nwl + std::string(" Dilates:    ") + tab + std::to_string(DilationH) + std::string("x") + std::to_string(DilationW));
				description.append(nwl + std::string(" Kernel:     ") + tab + std::to_string(DilationKernelH) + std::string("x") + std::to_string(DilationKernelW));
			}
			if (StrideH * StrideW > 1)
				description.append(nwl + std::string(" Stride:     ") + tab + std::to_string(StrideH) + std::string("x") + std::to_string(StrideW));
			if (HasPadding)
				description.append(nwl + std::string(" Padding:    ") + tab + std::to_string(PadH) + std::string("x") + std::to_string(PadW));

			description.append(GetWeightsDescription());

			auto mean = Float(0);
			auto variance = Float(0);
			for (auto c = 0ull; c < C; c++)
			{
				mean += RunningMean[c];
				variance += RunningVariance[c];
			}
			mean /= C;
			variance /= C;

			description.append(nwl + std::string(" Eps:        ") + tab + FloatToStringScientific(Eps));
			description.append(nwl + std::string(" Momentum:   ") + tab + FloatToString(Momentum));
			description.append(nwl + std::string(" Mean:       ") + tab + FloatToStringFixed(mean));
			description.append(nwl + std::string(" Variance:   ") + tab + FloatToStringFixed(variance));

			return description;
		}

		UInt FanIn() const final override
		{
			return InputLayer->C / Groups * KernelH * KernelW;
		}

		UInt FanOut() const final override
		{
			return C / Groups * KernelH * KernelW / StrideH * StrideW;
		}

		void InitializeDescriptors(const UInt batchSize) final override
		{
			std::vector<dnnl::memory::desc> memDesc;

			if (Groups > 1)
			{
				memDesc = std::vector<dnnl::memory::desc>({
					dnnl::memory::desc(dnnl::memory::dims({ dnnl::memory::dim(batchSize), dnnl::memory::dim(InputLayer->C), dnnl::memory::dim(InputLayer->H), dnnl::memory::dim(InputLayer->W) }), dnnl::memory::data_type::f32, NeuronsFormat),
					dnnl::memory::desc(dnnl::memory::dims({ dnnl::memory::dim(batchSize), dnnl::memory::dim(C), dnnl::memory::dim(H), dnnl::memory::dim(W) }), dnnl::memory::data_type::f32, NeuronsFormat),
					dnnl::memory::desc(dnnl::memory::dims({ dnnl::memory::dim(Groups), dnnl::memory::dim(C / Groups), dnnl::memory::dim(InputLayer->C / Groups), dnnl::memory::dim(KernelH), dnnl::memory::dim(KernelW) }), dnnl::memory::data_type::f32, dnnl::memory::format_tag::any),
					dnnl::memory::desc(dnnl::memory::dims({ dnnl::memory::dim(C) }), dnnl::memory::data_type::f32, dnnl::memory::format_tag::a) });
			}
			else
			{
				memDesc = std::vector<dnnl::memory::desc>({
					dnnl::memory::desc(dnnl::memory::dims({ dnnl::memory::dim(batchSize), dnnl::memory::dim(InputLayer->C), dnnl::memory::dim(InputLayer->H), dnnl::memory::dim(InputLayer->W) }), dnnl::memory::data_type::f32, NeuronsFormat),
					dnnl::memory::desc(dnnl::memory::dims({ dnnl::memory::dim(batchSize), dnnl::memory::dim(C), dnnl::memory::dim(H), dnnl::memory::dim(W) }), dnnl::memory::data_type::f32, NeuronsFormat),
					dnnl::memory::desc(dnnl::memory::dims({ dnnl::memory::dim(C), dnnl::memory::dim(InputLayer->C), dnnl::memory::dim(KernelH), dnnl::memory::dim(KernelW) }), dnnl::memory::data_type::f32, dnnl::memory::format_tag::any),
					dnnl::memory::desc(dnnl::memory::dims({ dnnl::memory::dim(C) }), dnnl::memory::data_type::f32, dnnl::memory::format_tag::a) });
			}

			const auto flagsInference = HasBias ? 
				dnnl::normalization_flags::use_global_stats | dnnl::normalization_flags::use_scale | dnnl::normalization_flags::use_shift 
				: dnnl::normalization_flags::use_global_stats;
			const auto flagsTraining = HasBias ? 
				dnnl::normalization_flags::use_scale | dnnl::normalization_flags::use_shift 
				: static_cast<dnnl::normalization_flags>(0U);

			bnFwdInferenceDesc = std::make_unique<dnnl::batch_normalization_forward::primitive_desc>(dnnl::batch_normalization_forward::primitive_desc(Device.engine, dnnl::prop_kind::forward_inference, memDesc[1], memDesc[1], Eps, flagsInference));

			bnFwdTrainingDesc = std::make_unique<dnnl::batch_normalization_forward::primitive_desc>(dnnl::batch_normalization_forward::primitive_desc(Device.engine, dnnl::prop_kind::forward_training, memDesc[1], memDesc[1], Eps, flagsTraining));

#ifdef DNN_CACHE_PRIMITIVES
			bnFwdInference = std::make_unique<dnnl::batch_normalization_forward>(dnnl::batch_normalization_forward(*bnFwdInferenceDesc));
			bnFwdTraining = std::make_unique<dnnl::batch_normalization_forward>(dnnl::batch_normalization_forward(*bnFwdTrainingDesc));
#endif

			convFwdDesc = std::make_unique<dnnl::convolution_forward::primitive_desc>(HasBias ? 
				dnnl::convolution_forward::primitive_desc(Device.engine, dnnl::prop_kind::forward, dnnl::algorithm::convolution_auto, memDesc[0], memDesc[2], memDesc[3], memDesc[1], Strides, Dilates, Padding, Padding) :
				dnnl::convolution_forward::primitive_desc(Device.engine, dnnl::prop_kind::forward, dnnl::algorithm::convolution_auto, memDesc[0], memDesc[2], memDesc[1], Strides, Dilates, Padding, Padding));

			convBwdWeightsDesc = std::make_unique<dnnl::convolution_backward_weights::primitive_desc>(HasBias ? 
				dnnl::convolution_backward_weights::primitive_desc(Device.engine, dnnl::algorithm::convolution_auto, memDesc[0], memDesc[2], memDesc[3], memDesc[1], Strides, Dilates, Padding, Padding, *convFwdDesc) :
				dnnl::convolution_backward_weights::primitive_desc(Device.engine, dnnl::algorithm::convolution_auto, memDesc[0], memDesc[2], memDesc[1], Strides, Dilates, Padding, Padding, *convFwdDesc));

			const auto flagsBackward = HasBias ? 
				dnnl::normalization_flags::use_scale | dnnl::normalization_flags::use_shift 
				: static_cast<dnnl::normalization_flags>(0U);

			bwdDesc = std::make_unique<dnnl::batch_normalization_backward::primitive_desc>(dnnl::batch_normalization_backward::primitive_desc(Device.engine, HasBias ? dnnl::prop_kind::backward : dnnl::prop_kind::backward_data, memDesc[1], *InputLayerBwd->DiffDstMemDesc, memDesc[1], Eps, flagsBackward, *bnFwdTrainingDesc));

			bwdAddDesc = std::make_unique<dnnl::binary::primitive_desc>(dnnl::binary::primitive_desc(Device.engine, dnnl::algorithm::binary_add, *InputLayerBwd->DiffDstMemDesc, *InputLayerBwd->DiffDstMemDesc, *InputLayerBwd->DiffDstMemDesc));

			if (*WeightsMemDesc != convFwdDesc->weights_desc())
			{
				auto memWeights = dnnl::memory(*WeightsMemDesc, Device.engine, Weights.data());

				auto weights = FloatVector(convFwdDesc->weights_desc().get_size() / sizeof(Float));
				auto weightsMem = dnnl::memory(convFwdDesc->weights_desc(), Device.engine, weights.data());

				dnnl::reorder(memWeights, weightsMem).execute(Device.stream, std::unordered_map<int, dnnl::memory>{ {DNNL_ARG_FROM, memWeights}, { DNNL_ARG_TO, weightsMem } });
				Device.stream.wait();

				Weights = weights;
				WeightsMemDesc = std::make_unique<dnnl::memory::desc>(convFwdDesc->weights_desc());
			}

			WeightsFormat = GetMemoryFormat(*WeightsMemDesc);
			
			DstMemDesc = std::make_unique<dnnl::memory::desc>(convFwdDesc->dst_desc());
			DiffDstMemDesc = std::make_unique<dnnl::memory::desc>(convFwdDesc->dst_desc());

			reorderConvFwdSrc = convFwdDesc->src_desc() != *InputLayer->DstMemDesc;
			reorderBnFwdInferenceSrc = bnFwdInferenceDesc->src_desc() != *DstMemDesc;
			reorderBnFwdTrainingSrc = bnFwdTrainingDesc->src_desc() != *DstMemDesc;
			reorderBwdWeightsSrc = convBwdWeightsDesc->src_desc() != *InputLayer->DstMemDesc;
			reorderBwdWeightsDiff = convBwdWeightsDesc->diff_dst_desc() != *DiffDstMemDesc;
			reorderBwdWeightsDiffWeights = convBwdWeightsDesc->diff_weights_desc() != *WeightsMemDesc;
			reorderBwdDiffSrc = bwdDesc->src_desc() != *InputLayer->DstMemDesc;
			reorderBwdDiffDst = bwdDesc->diff_dst_desc() != (!InplaceBwd ? *DiffDstMemDesc : *InputLayerBwd->DiffDstMemDesc);

#ifdef DNN_CACHE_PRIMITIVES
			convFwd = std::make_unique<dnnl::convolution_forward>(dnnl::convolution_forward(*convFwdDesc));
			bnFwdInference = std::make_unique<dnnl::batch_normalization_forward>(dnnl::batch_normalization_forward(*bnFwdInferenceDesc));
			bnFwdTraining = std::make_unique<dnnl::batch_normalization_forward>(dnnl::batch_normalization_forward(*bnFwdTrainingDesc));
			convBwdWeights = std::make_unique<dnnl::convolution_backward_weights>(dnnl::convolution_backward_weights(*convBwdWeightsDesc));
			bwd = std::make_unique<dnnl::batch_normalization_backward>(dnnl::batch_normalization_backward(*bwdDesc));
			bwdAdd = std::make_unique<dnnl::binary>(dnnl::binary(*bwdAddDesc));
#endif
		}

		bool Lockable() const final override
		{
			return WeightCount > 0;
		}

		void ForwardProp(const UInt batchSize, const bool training) final override
		{
			const auto& memSrc = dnnl::memory(*InputLayer->DstMemDesc, Device.engine, InputLayer->Neurons.data());
			auto srcMem = reorderConvFwdSrc ? dnnl::memory(convFwdDesc->src_desc(), Device.engine) : memSrc;

			if (reorderConvFwdSrc)
			{
				dnnl::reorder(memSrc, srcMem).execute(Device.stream, std::unordered_map<int, dnnl::memory>{ {DNNL_ARG_FROM, memSrc}, { DNNL_ARG_TO, srcMem } });
				Device.stream.wait();
			}

			const auto& weightsMem = dnnl::memory(convFwdDesc->weights_desc(), Device.engine, Weights.data());
			auto convDstMem = dnnl::memory(*DstMemDesc, Device.engine);

			if (HasBias)
			{
				auto biasesMem = dnnl::memory(convFwdDesc->bias_desc(), Device.engine, Biases.data());
#ifdef DNN_CACHE_PRIMITIVES
				convFwd->execute(Device.stream, std::unordered_map<int, dnnl::memory>{ {DNNL_ARG_SRC, srcMem}, { DNNL_ARG_WEIGHTS, weightsMem }, { DNNL_ARG_BIAS, biasesMem }, { DNNL_ARG_DST, convDstMem } });
#else
				dnnl::convolution_forward(*convFwdDesc).execute(Device.stream, std::unordered_map<int, dnnl::memory>{ {DNNL_ARG_SRC, srcMem}, { DNNL_ARG_WEIGHTS, weightsMem }, { DNNL_ARG_BIAS, biasesMem }, { DNNL_ARG_DST, convDstMem } });
#endif
			}
			else
#ifdef DNN_CACHE_PRIMITIVES
				convFwd->execute(Device.stream, std::unordered_map<int, dnnl::memory>{ {DNNL_ARG_SRC, srcMem}, { DNNL_ARG_WEIGHTS, weightsMem }, { DNNL_ARG_DST, convDstMem } });
#else
				dnnl::convolution_forward(*convFwdDesc).execute(Device.stream, std::unordered_map<int, dnnl::memory>{ {DNNL_ARG_SRC, srcMem}, { DNNL_ARG_WEIGHTS, weightsMem }, { DNNL_ARG_DST, convDstMem } });
#endif

			Device.stream.wait();

			if (reorderBnFwdTrainingSrc)
			{
				auto bnSrcMem = dnnl::memory(bnFwdTrainingDesc->src_desc(), Device.engine);
				dnnl::reorder(convDstMem, bnSrcMem).execute(Device.stream, std::unordered_map<int, dnnl::memory>{ {DNNL_ARG_FROM, convDstMem}, { DNNL_ARG_TO, bnSrcMem } });
				Device.stream.wait();

				if (training)
				{
					auto memMean = dnnl::memory(bnFwdTrainingDesc->mean_desc(), Device.engine, Mean.data());
					auto memVariance = dnnl::memory(bnFwdTrainingDesc->variance_desc(), Device.engine, Variance.data());
					auto dstMem = dnnl::memory(*DstMemDesc, Device.engine, Neurons.data());

					if (HasBias)
					{
						auto scaleMemory = dnnl::memory(*WeightsMemDesc, Device.engine, Weights.data() + (Groups > 1 ? C * InputLayer->C / Groups * KernelH * KernelW : C * InputLayer->C * KernelH * KernelW));
						auto shiftMemory = dnnl::memory(*WeightsMemDesc, Device.engine, Biases.data());

#ifdef DNN_CACHE_PRIMITIVES
						bnFwdTraining->execute(Device.stream, std::unordered_map<int, dnnl::memory>{ {DNNL_ARG_SRC, bnSrcMem}, { DNNL_ARG_MEAN, memMean }, { DNNL_ARG_VARIANCE, memVariance }, { DNNL_ARG_SCALE, scaleMemory }, { DNNL_ARG_SHIFT, shiftMemory }, { DNNL_ARG_DST, dstMem } });
#else
						dnnl::batch_normalization_forward(*bnFwdTrainingDesc).execute(Device.stream, std::unordered_map<int, dnnl::memory>{ {DNNL_ARG_SRC, bnSrcMem}, { DNNL_ARG_MEAN, memMean }, { DNNL_ARG_VARIANCE, memVariance }, { DNNL_ARG_SCALE, scaleMemory }, { DNNL_ARG_SHIFT, shiftMemory }, { DNNL_ARG_DST, dstMem } });
#endif
					}
					else
#ifdef DNN_CACHE_PRIMITIVES
						bnFwdTraining->execute(Device.stream, std::unordered_map<int, dnnl::memory>{ {DNNL_ARG_SRC, bnSrcMem}, { DNNL_ARG_MEAN, memMean }, { DNNL_ARG_VARIANCE, memVariance }, { DNNL_ARG_DST, dstMem } });
#else
						dnnl::batch_normalization_forward(*bnFwdTrainingDesc).execute(Device.stream, std::unordered_map<int, dnnl::memory>{ {DNNL_ARG_SRC, bnSrcMem}, { DNNL_ARG_MEAN, memMean }, { DNNL_ARG_VARIANCE, memVariance }, { DNNL_ARG_DST, dstMem } });
#endif

					Device.stream.wait();

					const auto unbiasedFactor = Float(batchSize * HW()) / Float(batchSize * HW() - 1);
					for (auto c = 0ull; c < C; c++)
					{
						RunningMean[c] = (Momentum * RunningMean[c]) + (OneMinusMomentum * Mean[c]);
						RunningVariance[c] = (Momentum * RunningVariance[c]) + (OneMinusMomentum * Variance[c] * unbiasedFactor);
					}

#ifndef DNN_LEAN
					if (!InplaceBwd)
						fast_memzero(NeuronsD1.data(), PaddedCDHW() * batchSize * sizeof(Float));
#else
					DNN_UNREF_PAR(batchSize);
#endif // DNN_LEAN
				}
				else
				{
					auto memMean = dnnl::memory(bnFwdInferenceDesc->mean_desc(), Device.engine, RunningMean.data());
					auto memVariance = dnnl::memory(bnFwdInferenceDesc->variance_desc(), Device.engine, RunningVariance.data());
					auto dstMem = dnnl::memory(*DstMemDesc, Device.engine, Neurons.data());

					if (HasBias)
					{
						auto scaleMemory = dnnl::memory(*WeightsMemDesc, Device.engine, Weights.data() + (Groups > 1 ? C * InputLayer->C / Groups * KernelH * KernelW : C * InputLayer->C * KernelH * KernelW));
						auto shiftMemory = dnnl::memory(*WeightsMemDesc, Device.engine, Biases.data());

#ifdef DNN_CACHE_PRIMITIVES
						bnFwdInference->execute(Device.stream, std::unordered_map<int, dnnl::memory>{ {DNNL_ARG_SRC, bnSrcMem}, { DNNL_ARG_MEAN, memMean }, { DNNL_ARG_VARIANCE, memVariance }, { DNNL_ARG_SCALE, scaleMemory }, { DNNL_ARG_SHIFT, shiftMemory }, { DNNL_ARG_DST, dstMem } });
#else
						dnnl::batch_normalization_forward(*bnFwdInferenceDesc).execute(Device.stream, std::unordered_map<int, dnnl::memory>{ {DNNL_ARG_SRC, bnSrcMem}, { DNNL_ARG_MEAN, memMean }, { DNNL_ARG_VARIANCE, memVariance }, { DNNL_ARG_SCALE, scaleMemory }, { DNNL_ARG_SHIFT, shiftMemory }, { DNNL_ARG_DST, dstMem } });
#endif
					}
					else
#ifdef DNN_CACHE_PRIMITIVES
						bnFwdInference->execute(Device.stream, std::unordered_map<int, dnnl::memory>{ {DNNL_ARG_SRC, bnSrcMem}, { DNNL_ARG_MEAN, memMean }, { DNNL_ARG_VARIANCE, memVariance }, { DNNL_ARG_DST, dstMem } });
#else
						dnnl::batch_normalization_forward(*bnFwdInferenceDesc).execute(Device.stream, std::unordered_map<int, dnnl::memory>{ {DNNL_ARG_SRC, bnSrcMem}, { DNNL_ARG_MEAN, memMean }, { DNNL_ARG_VARIANCE, memVariance }, { DNNL_ARG_DST, dstMem } });
#endif

					Device.stream.wait();
				}
			}
			else
			{
				if (training)
				{
					auto memMean = dnnl::memory(bnFwdTrainingDesc->mean_desc(), Device.engine, Mean.data());
					auto memVariance = dnnl::memory(bnFwdTrainingDesc->variance_desc(), Device.engine, Variance.data());
					auto dstMem = dnnl::memory(*DstMemDesc, Device.engine, Neurons.data());

					if (HasBias)
					{
						auto scaleMemory = dnnl::memory(*WeightsMemDesc, Device.engine, Weights.data() + (Groups > 1 ? C * InputLayer->C / Groups * KernelH * KernelW : C * InputLayer->C * KernelH * KernelW));
						auto shiftMemory = dnnl::memory(*WeightsMemDesc, Device.engine, Biases.data());

#ifdef DNN_CACHE_PRIMITIVES
						bnFwdTraining->execute(Device.stream, std::unordered_map<int, dnnl::memory>{ {DNNL_ARG_SRC, convDstMem}, { DNNL_ARG_MEAN, memMean }, { DNNL_ARG_VARIANCE, memVariance }, { DNNL_ARG_SCALE, scaleMemory }, { DNNL_ARG_SHIFT, shiftMemory }, { DNNL_ARG_DST, dstMem } });
#else
						dnnl::batch_normalization_forward(*bnFwdTrainingDesc).execute(Device.stream, std::unordered_map<int, dnnl::memory>{ {DNNL_ARG_SRC, convDstMem}, { DNNL_ARG_MEAN, memMean }, { DNNL_ARG_VARIANCE, memVariance }, { DNNL_ARG_SCALE, scaleMemory }, { DNNL_ARG_SHIFT, shiftMemory }, { DNNL_ARG_DST, dstMem } });
#endif
					}
					else
#ifdef DNN_CACHE_PRIMITIVES
						bnFwdTraining->execute(Device.stream, std::unordered_map<int, dnnl::memory>{ {DNNL_ARG_SRC, convDstMem}, { DNNL_ARG_MEAN, memMean }, { DNNL_ARG_VARIANCE, memVariance }, { DNNL_ARG_DST, dstMem } });
#else
						dnnl::batch_normalization_forward(*bnFwdTrainingDesc).execute(Device.stream, std::unordered_map<int, dnnl::memory>{ {DNNL_ARG_SRC, convDstMem}, { DNNL_ARG_MEAN, memMean }, { DNNL_ARG_VARIANCE, memVariance }, { DNNL_ARG_DST, dstMem } });
#endif

					Device.stream.wait();

					const auto unbiasedFactor = Float(batchSize * HW()) / Float(batchSize * HW() - 1);
					for (auto c = 0ull; c < C; c++)
					{
						RunningMean[c] = (Momentum * RunningMean[c]) + (OneMinusMomentum * Mean[c]);
						RunningVariance[c] = (Momentum * RunningVariance[c]) + (OneMinusMomentum * Variance[c] * unbiasedFactor);
					}

#ifndef DNN_LEAN
					if (!InplaceBwd)
						fast_memzero(NeuronsD1.data(), PaddedCDHW() * batchSize * sizeof(Float));
#else
					DNN_UNREF_PAR(batchSize);
#endif // DNN_LEAN
				}
				else
				{
					auto memMean = dnnl::memory(bnFwdInferenceDesc->mean_desc(), Device.engine, RunningMean.data());
					auto memVariance = dnnl::memory(bnFwdInferenceDesc->variance_desc(), Device.engine, RunningVariance.data());
					auto dstMem = dnnl::memory(*DstMemDesc, Device.engine, Neurons.data());

					if (HasBias)
					{
						auto scaleMemory = dnnl::memory(*WeightsMemDesc, Device.engine, Weights.data() + (Groups > 1 ? C * InputLayer->C / Groups * KernelH * KernelW : C * InputLayer->C * KernelH * KernelW));
						auto shiftMemory = dnnl::memory(*WeightsMemDesc, Device.engine, Biases.data());

#ifdef DNN_CACHE_PRIMITIVES
						bnFwdInference->execute(Device.stream, std::unordered_map<int, dnnl::memory>{ {DNNL_ARG_SRC, convDstMem}, { DNNL_ARG_MEAN, memMean }, { DNNL_ARG_VARIANCE, memVariance }, { DNNL_ARG_SCALE, scaleMemory }, { DNNL_ARG_SHIFT, shiftMemory }, { DNNL_ARG_DST, dstMem } });
#else
						dnnl::batch_normalization_forward(*bnFwdInferenceDesc).execute(Device.stream, std::unordered_map<int, dnnl::memory>{ {DNNL_ARG_SRC, convDstMem}, { DNNL_ARG_MEAN, memMean }, { DNNL_ARG_VARIANCE, memVariance }, { DNNL_ARG_SCALE, scaleMemory }, { DNNL_ARG_SHIFT, shiftMemory }, { DNNL_ARG_DST, dstMem } });
#endif
					}
					else
#ifdef DNN_CACHE_PRIMITIVES
						bnFwdInference->execute(Device.stream, std::unordered_map<int, dnnl::memory>{ {DNNL_ARG_SRC, convDstMem}, { DNNL_ARG_MEAN, memMean }, { DNNL_ARG_VARIANCE, memVariance }, { DNNL_ARG_DST, dstMem } });
#else
						dnnl::batch_normalization_forward(*bnFwdInferenceDesc).execute(Device.stream, std::unordered_map<int, dnnl::memory>{ {DNNL_ARG_SRC, convDstMem}, { DNNL_ARG_MEAN, memMean }, { DNNL_ARG_VARIANCE, memVariance }, { DNNL_ARG_DST, dstMem } });
#endif

					Device.stream.wait();
				}
			}
#ifndef DNN_LEAN
			if (training)
				fast_memzero(NeuronsD1.data(), PaddedCDHW() * batchSize * sizeof(Float));
#else
			DNN_UNREF_PAR(batchSize);
#endif // DNN_LEAN
		}

		void BackwardProp(const UInt batchSize) final override
		{
#ifdef DNN_LEAN
			ZeroGradient(batchSize);
#else
			DNN_UNREF_PAR(batchSize);
#endif // DNN_LEAN

			const auto& memDiffDst = dnnl::memory(*DiffDstMemDesc, Device.engine, NeuronsD1.data());
			auto diffDstMem = reorderBwdWeightsDiff ? dnnl::memory(convBwdWeightsDesc->diff_dst_desc(), Device.engine) : memDiffDst;

			if (reorderBwdWeightsDiff)
			{
				dnnl::reorder(memDiffDst, diffDstMem).execute(Device.stream, std::unordered_map<int, dnnl::memory>{ {DNNL_ARG_FROM, memDiffDst}, { DNNL_ARG_TO, diffDstMem } });
				Device.stream.wait();
			}

			const auto& memSrc = dnnl::memory(*InputLayer->DstMemDesc, Device.engine, InputLayer->Neurons.data());
			auto srcMem = reorderBwdWeightsSrc ? dnnl::memory(convBwdWeightsDesc->src_desc(), Device.engine) : memSrc;

			if (reorderBwdWeightsSrc)
			{
				dnnl::reorder(memSrc, srcMem).execute(Device.stream, std::unordered_map<int, dnnl::memory>{ {DNNL_ARG_FROM, memSrc}, { DNNL_ARG_TO, srcMem } });
				Device.stream.wait();
			}

			auto convWeightsD1 = WeightsD1; // Convolution weights gradients are stored at beginning
			auto bnScaleD1 = FloatVector(C); // BatchNorm scale gradient
			auto bnshiftD1 = FloatVector(C); // BatchNorm shift gradient

			if (HasBias)
			{
				bnScaleD1.resize(C);
				bnshiftD1.resize(C);
			}

			auto memDiffWeights = dnnl::memory(*WeightsMemDesc, Device.engine, convWeightsD1.data());
			auto diffWeightsMem = reorderBwdWeightsDiffWeights ? dnnl::memory(convBwdWeightsDesc->diff_weights_desc(), Device.engine) : memDiffWeights;

#ifdef DNN_CACHE_PRIMITIVES
			convBwdWeights->execute(Device.stream, std::unordered_map<int, dnnl::memory>{ {DNNL_ARG_DIFF_DST, diffDstMem}, { DNNL_ARG_SRC, srcMem }, { DNNL_ARG_DIFF_WEIGHTS, diffWeightsMem } });
#else
			dnnl::convolution_backward_weights(*convBwdWeightsDesc).execute(Device.stream, std::unordered_map<int, dnnl::memory>{ {DNNL_ARG_DIFF_DST, diffDstMem}, { DNNL_ARG_SRC, srcMem }, { DNNL_ARG_DIFF_WEIGHTS, diffWeightsMem } });
#endif

			Device.stream.wait();

			if (reorderBwdWeightsDiffWeights)
			{
				dnnl::reorder(diffWeightsMem, memDiffWeights).execute(Device.stream, std::unordered_map<int, dnnl::memory>{ {DNNL_ARG_FROM, diffWeightsMem}, { DNNL_ARG_TO, memDiffWeights } });
				Device.stream.wait();
			}

			auto memMean = dnnl::memory(bwdDesc->mean_desc(), Device.engine, Mean.data());
			auto memVariance = dnnl::memory(bwdDesc->variance_desc(), Device.engine, Variance.data());
			auto memDiffSrc = SharesInput ? dnnl::memory(*InputLayerBwd->DiffDstMemDesc, Device.engine) : dnnl::memory(*InputLayerBwd->DiffDstMemDesc, Device.engine, InputLayerBwd->NeuronsD1.data());
			auto diffSrcMem = reorderBwdDiffSrc ? dnnl::memory(bwdDesc->diff_src_desc(), Device.engine) : memDiffSrc;

			if (HasBias)
			{
				auto scaleMemory = dnnl::memory(*WeightsMemDesc, Device.engine, Weights.data() + (Groups > 1 ? C * InputLayer->C / Groups * KernelH * KernelW : C * InputLayer->C * KernelH * KernelW));
				auto shiftMemory = dnnl::memory(*WeightsMemDesc, Device.engine, Biases.data());
				auto diffScaleMemory = dnnl::memory(*WeightsMemDesc, Device.engine, bnScaleD1.data());
				auto diffShiftMemory = dnnl::memory(*WeightsMemDesc, Device.engine, bnshiftD1.data());

#ifdef DNN_CACHE_PRIMITIVES
				bwd->execute(Device.stream, std::unordered_map<int, dnnl::memory>{ {DNNL_ARG_SRC, srcMem}, { DNNL_ARG_DIFF_DST, diffDstMem }, { DNNL_ARG_MEAN, memMean }, { DNNL_ARG_VARIANCE, memVariance }, { DNNL_ARG_SCALE, scaleMemory }, { DNNL_ARG_SHIFT, shiftMemory }, { DNNL_ARG_DIFF_SRC, diffSrcMem }, { DNNL_ARG_DIFF_SCALE, diffScaleMemory }, { DNNL_ARG_DIFF_SHIFT, diffShiftMemory } });
#else
				dnnl::batch_normalization_backward(*bwdDesc).execute(Device.stream, std::unordered_map<int, dnnl::memory>{ {DNNL_ARG_SRC, srcMem}, { DNNL_ARG_DIFF_DST, diffDstMem }, { DNNL_ARG_MEAN, memMean }, { DNNL_ARG_VARIANCE, memVariance }, { DNNL_ARG_SCALE, scaleMemory }, { DNNL_ARG_SHIFT, shiftMemory }, { DNNL_ARG_DIFF_SRC, diffSrcMem }, { DNNL_ARG_DIFF_SCALE, diffScaleMemory }, { DNNL_ARG_DIFF_SHIFT, diffShiftMemory } });
#endif
			}
			else
#ifdef DNN_CACHE_PRIMITIVES
				bwd->execute(Device.stream, std::unordered_map<int, dnnl::memory>{ {DNNL_ARG_SRC, srcMem}, { DNNL_ARG_DIFF_DST, diffDstMem }, { DNNL_ARG_MEAN, memMean }, { DNNL_ARG_VARIANCE, memVariance }, { DNNL_ARG_DIFF_SRC, diffSrcMem } });
#else
				dnnl::batch_normalization_backward(*bwdDesc).execute(Device.stream, std::unordered_map<int, dnnl::memory>{ {DNNL_ARG_SRC, srcMem}, { DNNL_ARG_DIFF_DST, diffDstMem }, { DNNL_ARG_MEAN, memMean }, { DNNL_ARG_VARIANCE, memVariance }, { DNNL_ARG_DIFF_SRC, diffSrcMem } });
#endif

			Device.stream.wait();

			if (reorderBwdDiffSrc)
			{
				dnnl::reorder(diffSrcMem, memDiffSrc).execute(Device.stream, std::unordered_map<int, dnnl::memory>{ {DNNL_ARG_FROM, diffSrcMem}, { DNNL_ARG_TO, memDiffSrc } });
				Device.stream.wait();
			}

			if (SharesInput)
			{
#ifdef DNN_CACHE_PRIMITIVES
				bwdAdd->execute(Device.stream, std::unordered_map<int, dnnl::memory>{ { DNNL_ARG_SRC_0, dnnl::memory(*InputLayerBwd->DiffDstMemDesc, Device.engine, InputLayerBwd->NeuronsD1.data()) }, { DNNL_ARG_SRC_1, memDiffSrc }, { DNNL_ARG_DST, dnnl::memory(*InputLayerBwd->DiffDstMemDesc, Device.engine, InputLayerBwd->NeuronsD1.data()) } });
#else
				dnnl::binary(*bwdAddDesc).execute(Device.stream, std::unordered_map<int, dnnl::memory>{ { DNNL_ARG_SRC_0, dnnl::memory(*InputLayerBwd->DiffDstMemDesc, Device.engine, InputLayerBwd->NeuronsD1.data()) }, { DNNL_ARG_SRC_1, memDiffSrc }, { DNNL_ARG_DST, dnnl::memory(*InputLayerBwd->DiffDstMemDesc, Device.engine, InputLayerBwd->NeuronsD1.data()) } });
#endif
				Device.stream.wait();
			}

#ifdef DNN_LEAN
			ReleaseGradient();
#endif // DNN_LEAN		
		}

		void ResetWeights(const Fillers weightsFiller, const FillerModes weightsFillerMode, const Float weightsGain, const Float weightsScale, const Fillers biasesFiller, const FillerModes biasesFillerMode, const Float biasesGain, const Float biasesScale) override
		{
			auto rndEngine = std::mt19937(Seed<unsigned>());

			const auto convWeightsCount = Groups > 1 ? Groups * (C / Groups) * (InputLayer->C / Groups) * KernelH * KernelW : C * InputLayer->C * KernelH * KernelW;
			auto weights = FloatVector(convWeightsCount);

			auto weightsScope = Float(FanIn());
			switch (weightsFillerMode)
			{
			case FillerModes::Avg:
				weightsScope = Float(FanIn() + FanOut()) / Float(2);
				break;
			case FillerModes::In:
				weightsScope = Float(FanIn());
				break;
			case FillerModes::Out:
				weightsScope = Float(FanOut());
				break;
			}

			switch (weightsFiller)
			{
			case Fillers::Constant:
			{
				std::fill_n(weights.begin(), convWeightsCount, weightsScale);
			}
			break;

			case Fillers::HeNormal:
			{
				auto stddev = weightsGain * std::sqrt(Float(2) / weightsScope);
				auto distribution = std::normal_distribution<Float>(Float(0), stddev);
				std::generate_n(weights.begin(), convWeightsCount, [&]() { return distribution(rndEngine); });
			}
			break;

			case Fillers::HeUniform:
			{
				auto limit = weightsGain * std::sqrt(Float(6) / weightsScope);
				auto distribution = std::uniform_real_distribution<Float>(-limit, limit);
				std::generate_n(weights.begin(), convWeightsCount, [&]() { return distribution(rndEngine); });
			}
			break;

			case Fillers::LeCunNormal:
			{
				auto stddev = weightsGain * std::sqrt(Float(1) / weightsScope);
				auto distribution = std::normal_distribution<Float>(Float(0), stddev);
				std::generate_n(weights.begin(), convWeightsCount, [&]() { return distribution(rndEngine); });
			}
			break;

			case Fillers::LeCunUniform:
			{
				auto limit = weightsGain * std::sqrt(Float(3) / weightsScope);
				auto distribution = std::uniform_real_distribution<Float>(-limit, limit);
				std::generate_n(weights.begin(), convWeightsCount, [&]() { return distribution(rndEngine); });
			}
			break;

			case Fillers::Normal:
			{
				auto distribution = std::normal_distribution<Float>(Float(0), weightsScale);
				std::generate_n(weights.begin(), convWeightsCount, [&]() { return distribution(rndEngine); });
			}
			break;

			case Fillers::TruncatedNormal:
			{
				const auto limit = 2 * std::abs(weightsScale);
				auto distribution = std::normal_distribution<Float>(Float(0), weightsScale);
				auto x = limit + Float(1);
				std::generate_n(weights.begin(), convWeightsCount, [&]()
				{
					do { x = distribution(rndEngine); } while (std::abs(x) > limit);
					return x;
				});
			}
			break;

			case Fillers::Uniform:
			{
				auto distribution = std::uniform_real_distribution<Float>(-weightsScale, weightsScale);
				std::generate_n(weights.begin(), convWeightsCount, [&]() { return distribution(rndEngine); });
			}
			break;

			case Fillers::XavierNormal:
			{
				auto stddev = weightsGain * std::sqrt(Float(2) / Float(FanIn() + FanOut()));
				auto distribution = std::normal_distribution<Float>(Float(0), stddev);
				std::generate_n(weights.begin(), convWeightsCount, [&]() { return distribution(rndEngine); });
			}
			break;

			case Fillers::XavierUniform:
			{
				auto limit = weightsGain * std::sqrt(Float(6) / Float(FanIn() + FanOut()));
				auto distribution = std::uniform_real_distribution<Float>(-limit, limit);
				std::generate_n(weights.begin(), convWeightsCount, [&]() { return distribution(rndEngine); });
			}
			break;
			}

			if (*PersistWeightsMemDesc != *WeightsMemDesc)
			{
				Weights.resize(WeightsMemDesc->get_size() / sizeof(Float));
				WeightsD1.resize(WeightsMemDesc->get_size() / sizeof(Float));

				auto memWeights = dnnl::memory(*PersistWeightsMemDesc, Device.engine, weights.data());
				auto weightsMem = dnnl::memory(*WeightsMemDesc, Device.engine, Weights.data());

				dnnl::reorder(memWeights, weightsMem).execute(Device.stream, { {DNNL_ARG_FROM, memWeights}, {DNNL_ARG_TO, weightsMem} });
				Device.stream.wait();
			}
			else
			{
				Weights.resize(convWeightsCount);
				WeightsD1.resize(convWeightsCount);

				std::copy(weights.begin(), weights.end(), Weights.begin());
			}

			if (HasBias)
			{
				auto biasesScope = Float(FanIn());
				switch (biasesFillerMode)
				{
				case FillerModes::Avg:
					biasesScope = Float(FanIn() + FanOut()) / Float(2);
					break;
				case FillerModes::In:
					biasesScope = Float(FanIn());
					break;
				case FillerModes::Out:
					biasesScope = Float(FanOut());
					break;
				}

				switch (biasesFiller)
				{
				case Fillers::Constant:
				{
					std::fill_n(Biases.begin(), BiasCount, biasesScale);
				}
				break;

				case Fillers::HeNormal:
				{
					auto stddev = biasesGain * std::sqrt(Float(2) / biasesScope);
					auto distribution = std::normal_distribution<Float>(Float(0), stddev);
					std::generate_n(Biases.begin(), BiasCount, [&]() { return distribution(rndEngine); });
				}
				break;

				case Fillers::HeUniform:
				{
					auto limit = biasesGain * std::sqrt(Float(6) / biasesScope);
					auto distribution = std::uniform_real_distribution<Float>(-limit, limit);
					std::generate_n(Biases.begin(), BiasCount, [&]() { return distribution(rndEngine); });
				}
				break;

				case Fillers::LeCunNormal:
				{
					auto stddev = biasesGain * std::sqrt(Float(1) / biasesScope);
					auto distribution = std::normal_distribution<Float>(Float(0), stddev);
					std::generate_n(Biases.begin(), BiasCount, [&]() { return distribution(rndEngine); });
				}
				break;

				case Fillers::LeCunUniform:
				{
					auto limit = biasesGain * std::sqrt(Float(3) / biasesScope);
					auto distribution = std::uniform_real_distribution<Float>(-limit, limit);
					std::generate_n(Biases.begin(), BiasCount, [&]() { return distribution(rndEngine); });
				}
				break;

				case Fillers::Normal:
				{
					auto distribution = std::normal_distribution<Float>(Float(0), biasesScale);
					std::generate_n(Biases.begin(), BiasCount, [&]() { return distribution(rndEngine); });
				}
				break;

				case Fillers::TruncatedNormal:
				{
					auto distribution = std::normal_distribution<Float>(Float(0), biasesScale);
					const auto limit = 2 * std::abs(biasesScale);
					auto x = limit + Float(1);
					std::generate_n(Biases.begin(), BiasCount, [&]()
					{
						do { x = distribution(rndEngine); } while (std::abs(x) > limit);
						return x;
					});
				}
				break;

				case Fillers::Uniform:
				{
					auto distribution = std::uniform_real_distribution<Float>(-biasesScale, biasesScale);
					std::generate_n(Biases.begin(), BiasCount, [&]() { return distribution(rndEngine); });
				}
				break;

				case Fillers::XavierNormal:
				{
					auto stddev = biasesGain * std::sqrt(Float(2) / Float(FanIn() + FanOut()));
					auto distribution = std::normal_distribution<Float>(Float(0), stddev);
					std::generate_n(Biases.begin(), BiasCount, [&]() { return distribution(rndEngine); });
				}
				break;

				case Fillers::XavierUniform:
				{
					auto limit = biasesGain * std::sqrt(Float(6) / Float(FanIn() + FanOut()));
					auto distribution = std::uniform_real_distribution<Float>(-limit, limit);
					std::generate_n(Biases.begin(), BiasCount, [&]() { return distribution(rndEngine); });
				}
				break;

				default:
					std::fill_n(Biases.begin(), BiasCount, Float(0));
					break;
				}
			}

			RunningMean.resize(PaddedC); std::fill(RunningMean.begin(), RunningMean.end(), Float(0));
			RunningVariance.resize(PaddedC); std::fill(RunningVariance.begin(), RunningVariance.end(), Float(1));
			DNN_UNREF_PAR(weightsFiller);
			DNN_UNREF_PAR(weightsFillerMode);
			DNN_UNREF_PAR(weightsGain);
			DNN_UNREF_PAR(weightsScale);
			DNN_UNREF_PAR(biasesFiller);
			DNN_UNREF_PAR(biasesFillerMode);
			DNN_UNREF_PAR(biasesGain);
			DNN_UNREF_PAR(biasesScale);
		}

		void Save(std::ostream& os, const bool persistOptimizer = false, const Optimizers optimizer = Optimizers::SGD) override
		{
			os.write(reinterpret_cast<const char*>(RunningMean.data()), std::streamsize(C * sizeof(Float)));
			os.write(reinterpret_cast<const char*>(RunningVariance.data()), std::streamsize(C * sizeof(Float)));

			Layer::Save(os, persistOptimizer, optimizer);
		}

		void Load(std::istream& is, const bool persistOptimizer = false, const Optimizers optimizer = Optimizers::SGD) override
		{
			is.read(reinterpret_cast<char*>(RunningMean.data()), std::streamsize(C * sizeof(Float)));
			is.read(reinterpret_cast<char*>(RunningVariance.data()), std::streamsize(C * sizeof(Float)));

			Layer::Load(is, persistOptimizer, optimizer);
		}
		
		std::streamsize GetWeightsSize(const bool persistOptimizer = false, const Optimizers optimizer = Optimizers::SGD) const override
		{
			return (2 * C * sizeof(Float)) + Layer::GetWeightsSize(persistOptimizer, optimizer);
		}

		ByteArray GetImage(const Byte fillColor) final override
		{
			const auto rangeWeights = GetColorRange<Float>(WeightsStats.Min, WeightsStats.Max);
			const auto rangeBiases = GetColorRange<Float>(BiasesStats.Min, BiasesStats.Max);

			auto weights = FloatVector();
			if (*WeightsMemDesc != *PersistWeightsMemDesc)
			{
				weights = FloatVector(WeightsMemDesc->get_size() / sizeof(Float));

				auto memWeights = dnnl::memory(*WeightsMemDesc, Device.engine, Weights.data());
				auto weightsMem = dnnl::memory(*PersistWeightsMemDesc, Device.engine, weights.data());

				dnnl::reorder(memWeights, weightsMem).execute(Device.stream, std::unordered_map<int, dnnl::memory>{ {DNNL_ARG_FROM, memWeights}, { DNNL_ARG_TO, weightsMem } });
				Device.stream.wait();
			}
			else
				weights = Weights;

			if (Groups > 1)
			{
				const auto border = 1ull;
				const auto pitchH = KernelH + border;
				const auto pitchW = KernelW + border;
				const auto width = C * pitchH + border;
				const auto height = (InputLayer->C / Groups) * pitchW + border;
				const auto biasOffset = height * width;
				auto image = ByteArray(biasOffset + width, fillColor);

				for (auto g = 0ull; g < Groups; g++)
				{
					for (auto c = 0ull; c < (C / Groups); c++)
					{
						const auto left = (g * (C / Groups) + c) * pitchH + border;
						for (auto r = 0ull; r < (InputLayer->C / Groups); r++)
						{
							const auto top = r * pitchW + border;
							const auto idx = ((g * (C / Groups) + c) * (InputLayer->C / Groups) + r) * KernelH * KernelW;
							for (auto y = 0ull; y < KernelH; y++)
								for (auto x = 0ull; x < KernelW; x++)
									image[((top + y) * width) + left + x] = GetColorFromRange<Float>(rangeWeights, WeightsStats.Min, weights[idx + (y * KernelW) + x]);
						}
						if (HasBias)
							image[left + biasOffset] = GetColorFromRange<Float>(rangeBiases, BiasesStats.Min, Biases[g * (C / Groups) + c]);
					}
				}

				return image;
			}
			else
			{
				if (InputLayer->C != 3)
				{
					const auto border = (KernelH == 1ull && KernelW == 1ull) ? 0ull : 1ull;
					const auto pitchH = KernelH + border;
					const auto pitchW = KernelW + border;
					const auto width = C * pitchH + border;
					const auto height = InputLayer->C * pitchW + border;
					const auto biasOffset = height * width;
					auto image = ByteArray(biasOffset + width, fillColor);

					for (auto c = 0ull; c < C; c++)
					{
						const auto left = c * pitchH + border;
						for (auto r = 0ull; r < InputLayer->C; r++)
						{
							const auto top = r * pitchW + border;
							const auto idx = (c * InputLayer->C + r) * KernelH * KernelW;
							for (auto y = 0ull; y < KernelH; y++)
								for (auto x = 0ull; x < KernelW; x++)
									image[((top + y) * width) + left + x] = GetColorFromRange<Float>(rangeWeights, WeightsStats.Min, weights[idx + (y * KernelW) + x]);
						}
						if (HasBias)
							image[left + biasOffset] = GetColorFromRange<Float>(rangeBiases, BiasesStats.Min, Biases[c]);
					}

					return image;
				}
				else
				{
					const auto border = 1ull;
					const auto pitchH = KernelH + border;
					const auto pitchW = KernelW + border;
					const auto width = C * pitchH + border;
					const auto height = pitchW + 3 * border;
					const auto size = width * height;
					const auto totalSize = 3 * size;
					auto image = ByteArray(totalSize, fillColor);

					auto mapping = 0ull;
					for (auto c = 0ull; c < C; c++)
					{
						const auto mapOffset = c * pitchH + border;
						for (auto inputC = 0ull; inputC < 3; inputC++)
						{
							const auto channelOffset = inputC * size;
							const auto mapIndex = mapping * KernelH * KernelW;

							for (auto y = 0ull; y < KernelW; y++)
								for (auto x = 0ull; x < KernelH; x++)
									image[x + mapOffset + ((border + y) * width) + channelOffset] = GetColorFromRange<Float>(rangeWeights, WeightsStats.Min, weights[x + (y * KernelW) + mapIndex]);
							
							if (HasBias)
								image[mapOffset + ((1ull + pitchW) * width) + channelOffset] = GetColorFromRange<Float>(rangeBiases, BiasesStats.Min, Biases[c]);

							mapping++;
						}
					}

					auto temp = ByteArray(totalSize);
					for (auto i = 0ull; i < size; i++)
					{
						temp[0 + (3 * i)] = image[i + (0 * size)];
						temp[1 + (3 * i)] = image[i + (1 * size)];
						temp[2 + (3 * i)] = image[i + (2 * size)];
					}
					
					image.release();

					return temp;
				}
			}
		}
	};
}

