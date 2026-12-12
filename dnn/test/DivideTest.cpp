//
// DivideTest.cpp - correctness tests for the dnn::Divide layer: the optimized
// ForwardProp / BackwardProp against the ForwardPropRef / BackwardPropRef
// reference implementations. The sweep over memory formats, broadcast
// configurations and batch sizes lives in OperationTest.h.
//
#include "OperationTest.h"

#include "Divide.h"

namespace
{
	// Divide caches forward args that point to stale memory after the slack
	// resizes, so the descriptors need to be rebuilt
	class DivideTest : public dnn::test::OperationTest<dnn::Divide, true>
	{
	protected:
		// the second input is the divisor: map its deterministic [-1, 1) values
		// to [1, 2) so that the divisor stays away from zero and the outputs
		// and gradients keep O(1) magnitudes
		dnn::Float SecondValue(const dnn::UInt64 seed, const dnn::UInt64 n, const dnn::UInt64 c, const dnn::UInt64 h, const dnn::UInt64 w) const override
		{
			return dnn::Float(1.0) + (dnn::test::TestValue(seed, n, c, h, w) + dnn::Float(1.0)) * dnn::Float(0.5);
		}
	};

	TEST_P(DivideTest, ForwardPropTrainingMatchesReference)
	{
		ForwardTraining();
	}

	TEST_P(DivideTest, ForwardPropInferenceMatchesReference)
	{
		ForwardInference();
	}

	TEST_P(DivideTest, BackwardPropMatchesReference)
	{
		BackwardProp();
	}

	INSTANTIATE_TEST_SUITE_P(Configs, DivideTest,
		dnn::test::OperationTestParamsGenerator(),
		dnn::test::OperationTestName{});
}
