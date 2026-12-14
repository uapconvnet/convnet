//
// AverageTest.cpp - correctness tests for the dnn::Average layer: the optimized
// ForwardProp / BackwardProp against the ForwardPropRef / BackwardPropRef
// reference implementations. The sweep over memory formats, broadcast
// configurations and batch sizes lives in OperationTest.h.
//
#include "OperationTest.h"

#include "Average.h"

namespace
{
	// Average caches the forward args (and the 0.5 scales) built in
	// InitializeDescriptors, so the descriptors do not need to be rebuilt:
	// the inference forward recreates fwdArgs before every execute and the
	// training forward works directly on the buffers
	class AverageTest : public dnn::test::OperationTest<dnn::Average, false>
	{
	};

	TEST_P(AverageTest, ForwardPropTrainingMatchesReference)
	{
		ForwardTraining();
	}

	TEST_P(AverageTest, ForwardPropInferenceMatchesReference)
	{
		ForwardInference();
	}

	TEST_P(AverageTest, BackwardPropMatchesReference)
	{
		BackwardProp();
	}

	INSTANTIATE_TEST_SUITE_P(Configs, AverageTest,
		dnn::test::OperationTestParamsGenerator(),
		dnn::test::OperationTestName{});
}
