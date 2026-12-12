//
// MultiplyTest.cpp - correctness tests for the dnn::Multiply layer: the optimized
// ForwardProp / BackwardProp against the ForwardPropRef / BackwardPropRef
// reference implementations. The sweep over memory formats, broadcast
// configurations and batch sizes lives in OperationTest.h.
//
#include "OperationTest.h"

#include "Multiply.h"

namespace
{
	// Multiply caches forward args that point to stale memory after the slack
	// resizes, so the descriptors need to be rebuilt
	class MultiplyTest : public dnn::test::OperationTest<dnn::Multiply, true>
	{
	};

	TEST_P(MultiplyTest, ForwardPropTrainingMatchesReference)
	{
		ForwardTraining();
	}

	TEST_P(MultiplyTest, ForwardPropInferenceMatchesReference)
	{
		ForwardInference();
	}

	TEST_P(MultiplyTest, BackwardPropMatchesReference)
	{
		BackwardProp();
	}

	INSTANTIATE_TEST_SUITE_P(Configs, MultiplyTest,
		dnn::test::OperationTestParamsGenerator(),
		dnn::test::OperationTestName{});
}