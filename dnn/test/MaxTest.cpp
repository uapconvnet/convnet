//
// MaxTest.cpp - correctness tests for the dnn::Max layer: the optimized
// ForwardProp / BackwardProp against the ForwardPropRef / BackwardPropRef
// reference implementations. The sweep over memory formats, broadcast
// configurations and batch sizes lives in OperationTest.h.
//
#include "OperationTest.h"

#include "Max.h"

namespace
{
	// Max caches forward args that point to stale memory after the slack
	// resizes, so the descriptors need to be rebuilt
	class MaxTest : public dnn::test::OperationTest<dnn::Max, true>
	{
	};

	TEST_P(MaxTest, ForwardPropTrainingMatchesReference)
	{
		ForwardTraining();
	}

	TEST_P(MaxTest, ForwardPropInferenceMatchesReference)
	{
		ForwardInference();
	}

	TEST_P(MaxTest, BackwardPropMatchesReference)
	{
		BackwardProp();
	}

	INSTANTIATE_TEST_SUITE_P(Configs, MaxTest,
		dnn::test::OperationTestParamsGenerator(),
		dnn::test::OperationTestName{});
}
