//
// AddTest.cpp - correctness tests for the dnn::Add layer: the optimized
// ForwardProp / BackwardProp against the ForwardPropRef / BackwardPropRef
// reference implementations. The sweep over memory formats, broadcast
// configurations and batch sizes lives in OperationTest.h.
//
#include "OperationTest.h"

#include "Add.h"

namespace
{
	// Add does not cache forward args that become stale after the slack
	// resizes, so the descriptors do not need to be rebuilt
	class AddTest : public dnn::test::OperationTest<dnn::Add, false>
	{
	};

	TEST_P(AddTest, ForwardPropTrainingMatchesReference)
	{
		ForwardTraining();
	}

	TEST_P(AddTest, ForwardPropInferenceMatchesReference)
	{
		ForwardInference();
	}

	TEST_P(AddTest, BackwardPropMatchesReference)
	{
		BackwardProp();
	}

	INSTANTIATE_TEST_SUITE_P(Configs, AddTest,
		dnn::test::OperationTestParamsGenerator(),
		dnn::test::OperationTestName{});
}