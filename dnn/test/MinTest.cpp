//
// MinTest.cpp - correctness tests for the dnn::Min layer: the optimized
// ForwardProp / BackwardProp against the ForwardPropRef / BackwardPropRef
// reference implementations. The sweep over memory formats, broadcast
// configurations and batch sizes lives in OperationTest.h.
//
#include "OperationTest.h"

#include "Min.h"

namespace
{
	// Min caches forward args that point to stale memory after the slack
	// resizes, so the descriptors need to be rebuilt
	class MinTest : public dnn::test::OperationTest<dnn::Min, true>
	{
	};

	TEST_P(MinTest, ForwardPropTrainingMatchesReference)
	{
		ForwardTraining();
	}

	TEST_P(MinTest, ForwardPropInferenceMatchesReference)
	{
		ForwardInference();
	}

	TEST_P(MinTest, BackwardPropMatchesReference)
	{
		BackwardProp();
	}

	INSTANTIATE_TEST_SUITE_P(Configs, MinTest,
		dnn::test::OperationTestParamsGenerator(),
		dnn::test::OperationTestName{});
}
