//
// SubstractTest.cpp - correctness tests for the dnn::Substract layer: the optimized
// ForwardProp / BackwardProp against the ForwardPropRef / BackwardPropRef
// reference implementations. The sweep over memory formats, broadcast
// configurations and batch sizes lives in OperationTest.h.
//
#include "OperationTest.h"

#include "Substract.h"

namespace
{
	// Substract caches forward args that point to stale memory after the slack
	// resizes, so the descriptors need to be rebuilt
	class SubstractTest : public dnn::test::OperationTest<dnn::Substract, true>
	{
	};

	TEST_P(SubstractTest, ForwardPropTrainingMatchesReference)
	{
		ForwardTraining();
	}

	TEST_P(SubstractTest, ForwardPropInferenceMatchesReference)
	{
		ForwardInference();
	}

	TEST_P(SubstractTest, BackwardPropMatchesReference)
	{
		BackwardProp();
	}

	INSTANTIATE_TEST_SUITE_P(Configs, SubstractTest,
		dnn::test::OperationTestParamsGenerator(),
		dnn::test::OperationTestName{});
}
