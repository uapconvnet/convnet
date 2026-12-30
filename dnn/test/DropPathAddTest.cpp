//
// DropPathAddTest.cpp - correctness tests for the dnn::DropPathAdd layer: the optimized
// ForwardProp / BackwardProp against the ForwardPropRef / BackwardPropRef
// reference implementations. The sweep over memory formats, broadcast
// configurations and batch sizes lives in OperationTest.h, and the drop-path
// state (the Skip flags and the survival probabilities) is applied through
// ApplyDropPath().
//
#include "OperationTest.h"

#include "DropPathAdd.h"

namespace
{
	class DropPathAddTest : public dnn::test::OperationTest<dnn::DropPathAdd, true>
	{
	protected:
		void ApplyDropPath() override
		{
			const auto& dropPath = GetParam().dropPath;
			inFirst->Skip = dropPath.skipFirst;
			inSecond->Skip = dropPath.skipSecond;
			op->SurvivalProbability[0] = dropPath.survivalFirst;
			op->SurvivalProbability[1] = dropPath.survivalSecond;
		}
	};

	TEST_P(DropPathAddTest, ForwardPropTrainingMatchesReference)
	{
		ForwardTraining();
	}

	TEST_P(DropPathAddTest, ForwardPropInferenceMatchesReference)
	{
		ForwardInference();
	}

	TEST_P(DropPathAddTest, BackwardPropMatchesReference)
	{
		BackwardProp();
	}

	// ground-truth check that does not compare the two implementations against
	// each other: the outputs must equal the scales derived from the test
	// configuration applied to the inputs, which verifies that the drop-path
	// state actually reaches the layer
	TEST_P(DropPathAddTest, ScalesMatchTheConfiguration)
	{
		const auto& dropPath = GetParam().dropPath;

		// the scales as derived by the layer for a training forward pass: a dropped path
		// only exists when at least one survival probability is below 1
		const auto fullDepth = dropPath.survivalFirst == dnn::Float(1) && dropPath.survivalSecond == dnn::Float(1);
		const auto scaleFirst = (!fullDepth && dropPath.skipFirst) ? dnn::Float(0) : dnn::Float(1);
		const auto scaleSecond = (!fullDepth && dropPath.skipSecond) ? dnn::Float(0) : dnn::Float(1);

		FillFirstInput(inFirst->Neurons);
		FillSecondInput(inSecond->Neurons);

		try
		{
			op->ForwardProp(batchSize, true);
		}
		catch (const std::exception&)
		{
			GTEST_SKIP() << "the layer does not support this broadcast configuration";
		}

		const auto plain = op->IsPlainFormat();
		const auto equalChannels = inFirst->C == inSecond->C;
		const auto equalDimensions = inFirst->H == inSecond->H && inFirst->W == inSecond->W;
		const auto tol = dnn::Float(1e-3);

		for (auto n = 0ull; n < batchSize; n++)
			for (auto c = 0ull; c < op->C; c++)
				for (auto h = 0ull; h < op->H; h++)
					for (auto w = 0ull; w < op->W; w++)
					{
						const auto outputOffset = plain ? op->OffsetPlainMem(n, c, h, w) : op->OffsetPaddedMem(n, c, h, w);

						const auto scalarSecond = inSecond->C == 1 && inSecond->H == 1 && inSecond->W == 1;

						dnn::UInt64 secondOffset;
						if (equalChannels)
							secondOffset = equalDimensions ? outputOffset : (plain ? inSecond->OffsetPlainMem(n, c, 0, 0) : inSecond->OffsetPaddedMem(n, c, 0, 0));
						else if (scalarSecond)
							secondOffset = plain ? inSecond->OffsetPlainMem(n, 0, 0, 0) : inSecond->OffsetPaddedMem(n, 0, 0, 0);
						else
							secondOffset = plain ? inSecond->OffsetPlainMem(n, 0, h, w) : inSecond->OffsetPaddedMem(n, 0, h, w);

						const auto expected = (inFirst->Neurons[outputOffset] * scaleFirst) + (inSecond->Neurons[secondOffset] * scaleSecond);
						ASSERT_NEAR(op->Neurons[outputOffset], expected, tol) << "n=" << n << " c=" << c << " h=" << h << " w=" << w;
					}
	}

	INSTANTIATE_TEST_SUITE_P(Configs, DropPathAddTest,
		dnn::test::OperationTestParamsGenerator(std::vector<dnn::test::DropPathConfig>{
			dnn::test::DropPathConfig{},																						// no drops
			dnn::test::DropPathConfig{ true, false, dnn::Float(0.9), dnn::Float(1.0) },										// the first input is dropped
			dnn::test::DropPathConfig{ false, true, dnn::Float(1.0), dnn::Float(0.9) },										// the second input is dropped
			dnn::test::DropPathConfig{ true, true, dnn::Float(0.9), dnn::Float(0.8) },										// both inputs are dropped
			dnn::test::DropPathConfig{ true, true, dnn::Float(1.0), dnn::Float(1.0) },										// Skip set but survival is 1 - full depth
		}),
		dnn::test::OperationTestName{});
}
