using System;
using System.ComponentModel;
using System.Diagnostics;
using System.IO;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Text;
using Avalonia;
using Avalonia.Data;
using Avalonia.Media.Imaging;
using Avalonia.Platform;
using CsvHelper;
using Float = System.Single;
using UInt64 = System.UInt64;


namespace Interop
{
    public enum TaskStates
    {
        Paused = 0,
		Running = 1,
		Stopped = 2
	};

    public enum States
    {
        Idle = 0,
		NewEpoch = 1,
		Testing = 2,
		Training = 3,
		SaveWeights = 4,
		Completed = 5
	};

    public enum Optimizers
    {
        AdaBelief = 0,
        AdaBound = 1,
        AdaBoundW = 2,
        AdaDelta = 3,
        AdaGrad = 4,
        Adam = 5,
        Adamax = 6,
        AdamS = 7,
        AdamW = 8,
        AmsBound = 9,
        AmsBoundW = 10,
        DiffGrad = 11,
        NAG = 12,
        RMSProp = 13,
        SGD = 14,
        SGDMomentum = 15,
        SGDW = 16
    };

    public enum Costs
    {
        BinaryCrossEntropy = 0,
		CategoricalCrossEntropy = 1,
		MeanAbsoluteEpsError = 2,
		MeanAbsoluteError = 3,
		MeanSquaredError = 4,
		SmoothHinge = 5
	};

    public enum Fillers
    {
        Constant = 0,
        HeNormal = 1,
        HeUniform = 2,
        LeCunNormal = 3,
		LeCunUniform = 4,
        Normal = 5,
        TruncatedNormal = 6,
        Uniform = 7,
		XavierNormal = 8,
		XavierUniform = 9
	};

    public enum FillerModes
    {
        Avg = 0,
		In = 1,
		Out = 2
	};

    public enum LayerTypes
    {
        Activation = 0,
		Add = 1,
		Average = 2,
		AvgPooling = 3,
		BatchNorm = 4,
		BatchNormActivation = 5,
		BatchNormActivationDropout = 6,
		BatchNormRelu = 7,
		ChannelSplit = 8,
		ChannelSplitRatioLeft = 9,
		ChannelSplitRatioRight = 10,
		ChannelZeroPad = 11,
		Concat = 12,
		Convolution = 13,
		ConvolutionTranspose = 14,
		Cost = 15,
		Dense = 16,
		DepthwiseConvolution = 17,
		Divide = 18,
		DropPathAdd = 19,
		Dropout = 20,
		GlobalAvgPooling = 21,
		GlobalMaxPooling = 22,
		GroupNorm = 23,
		Input = 24,
		LayerNorm = 25,
		LocalResponseNorm = 26,
		LogSoftmax = 27,
		Max = 28,
		MaxPooling = 29,
		Min = 30,
		Multiply = 31,
		PRelu = 32,
		Reduction = 33,
		Resampling = 34,
		Shuffle = 35,
		Softmax = 36,
		Substract = 37
    };

    public enum Activations
    {
        Abs = 0,
		ASinh = 1,
		BoundedRelu = 2,
		Clip = 3,
		ClipV2 = 4,			//
		Elu = 5,			//
		Exp = 6,			//
		GeluErf = 7,
		GeluTanh = 8,
		HardSigmoid = 9,
		HardSwish = 10,
		Linear = 11,
		Log = 12,
		LogSigmoid = 13,
		Mish = 14,
		Pow = 15,
		Relu = 16,			//
		Round = 17,
		Selu = 18,
		Sigmoid = 19,		//
		SoftPlus = 20,
		SoftRelu = 21,
		SoftSign = 22,
		Sqrt = 23,			//
		Square = 24,
		Swish = 25,
		Tanh = 26,			//
		TanhExp = 27
	};

    public enum Algorithms
    {
        Linear = 0,
        Nearest = 1
    };

    public enum ReduceOperations
    {
        Avg = 0,
        Max = 1,
        Min = 2,
        Mul = 3,
        Sum = 4
    };

    public enum Datasets
    {
        cifar10 = 0,
		cifar100 = 1,
		fashionmnist = 2,
		mnist = 3,
		tinyimagenet = 4
	};

    public enum Positions
    {
        TopLeft = 0,
		TopRight = 1,
		BottomLeft = 2,
		BottomRight = 3,
		Center = 4
	};

    public enum Interpolations
    {
        Cubic = 0,
		Linear = 1,
		Nearest = 2
	};

    [StructLayout(LayoutKind.Sequential, CharSet = CharSet.Ansi)]
    public struct TrainingRate
    {
        public Optimizers Optimizer;
        public Float Momentum;
        public Float Beta2;
        public Float L2Penalty;
        public Float Dropout;
        public Float Eps;
        public UInt64 N;
        public UInt64 D;
        public UInt64 H;
        public UInt64 W;
        public UInt64 PadD;
        public UInt64 PadH;
        public UInt64 PadW;
        public UInt64 Cycles;
        public UInt64 Epochs;
        public UInt64 EpochMultiplier;
        public Float MaximumRate;
        public Float MinimumRate;
        public Float FinalRate;
        public Float Gamma;
        public UInt64 DecayAfterEpochs;
        public Float DecayFactor;
        [MarshalAs(UnmanagedType.U1)]
        public bool HorizontalFlip;
        [MarshalAs(UnmanagedType.U1)]
        public bool VerticalFlip;
        public Float InputDropout;
        public Float Cutout;
        [MarshalAs(UnmanagedType.U1)]
        public bool CutMix;
        public Float AutoAugment;
        public Float ColorCast;
        public UInt64 ColorAngle;
        public Float Distortion;
        public Interpolations Interpolation;
        public Float Scaling;
        public Float Rotation;

        public TrainingRate() 
        { 
			Optimizer = Optimizers.NAG;
            Momentum = (Float)0.9;
            Beta2 = (Float)0.999;
            L2Penalty = (Float)0.0005;
            Dropout = (Float)0;
            Eps = (Float)1E-08;
            N = 1;
            D = 1;
            H = 32;
            W = 32;
            PadD = 0;
            PadH = 4;
            PadW = 4;
            Cycles = 1;
            Epochs = 200;
            EpochMultiplier = 1;
            MaximumRate = (Float)0.05;
            MinimumRate = (Float)0.0001;
            FinalRate = (Float)0.1;
            Gamma = (Float)0.003;
            DecayAfterEpochs = 1;
            DecayFactor = (Float)1;
            HorizontalFlip = false;
            VerticalFlip = false;
            InputDropout = (Float)0;
            Cutout = (Float)0;
            CutMix = false;
            AutoAugment = (Float)0;
            ColorCast = (Float)0;
            ColorAngle = 0;
            Distortion = (Float)0;
            Interpolation = Interpolations.Cubic;
            Scaling = (Float)10.0;
            Rotation = (Float)10.0;
		}

        public TrainingRate(Optimizers optimizer, Float momentum, Float beta2, Float l2penalty, Float dropout, Float eps, UInt64 n, UInt64 d, UInt64 h, UInt64 w, UInt64 padD, UInt64 padH, UInt64 padW, UInt64 cycles, UInt64 epochs, UInt64 epochMultiplier, Float maximumRate, Float minimumRate, Float finalRate, Float gamma, UInt64 decayAfterEpochs, Float decayFactor, bool horizontalFlip, bool verticalFlip, Float inputDropout, Float cutout, bool cutMix, Float autoAugment, Float colorCast, UInt64 colorAngle, Float distortion, Interpolations interpolation, Float scaling, Float rotation)
        {
            Optimizer = optimizer;
            Momentum = momentum;
            Beta2 = beta2;
            L2Penalty = l2penalty;
            Dropout = dropout;
            Eps = eps;
            N = n;
            D = d;
            H = h;
            W = w;
            PadD = padD;
            PadH = padH;
            PadW = padW;
            Cycles = cycles;
            Epochs = epochs;
            EpochMultiplier = epochMultiplier;
            MaximumRate = maximumRate;
            MinimumRate = minimumRate;
            FinalRate = finalRate;
            Gamma = gamma;
            DecayAfterEpochs = decayAfterEpochs;
            DecayFactor = decayFactor;
            HorizontalFlip = horizontalFlip;
            VerticalFlip =verticalFlip;
            InputDropout =inputDropout;
            Cutout = cutout;
            CutMix = cutMix;
            AutoAugment = autoAugment;
            ColorCast = colorCast;
            ColorAngle = colorAngle;
            Distortion = distortion;
            Interpolation = interpolation;
            Scaling = scaling;
            Rotation = rotation;
        }
    };

    [StructLayout(LayoutKind.Sequential, CharSet = CharSet.Ansi)]
    public struct TrainingStrategy
    {
        public Float Epochs;
        public UInt64 N;
        public UInt64 D;
        public UInt64 H;
        public UInt64 W;
        public UInt64 PadD;
        public UInt64 PadH;
        public UInt64 PadW;
        public Float Momentum;
        public Float Beta2;
        public Float Gamma;
        public Float L2Penalty;
        public Float Dropout;
        [MarshalAs(UnmanagedType.U1)]
        public bool HorizontalFlip;
        [MarshalAs(UnmanagedType.U1)]
        public bool VerticalFlip;
        public Float InputDropout;
        public Float Cutout;
        [MarshalAs(UnmanagedType.U1)]
        public bool CutMix;
        public Float AutoAugment;
        public Float ColorCast;
        public UInt64 ColorAngle;
        public Float Distortion;
        public Interpolations Interpolation;
        public Float Scaling;
        public Float Rotation;

        public TrainingStrategy()
        {
            Epochs = 1;
            N = 128;
            D = 1;
            H = 32;
            W = 32;
            PadD = 0;
            PadH = 4;
            PadW = 4;
            Momentum = (Float)0.9;
            Beta2 = (Float)0.999;
            Gamma = (Float)0.003;
            L2Penalty = (Float)0.0005;
            Dropout = (Float)0;
            HorizontalFlip = false;
            VerticalFlip = false;
            InputDropout = (Float)0;
            Cutout = (Float)0;
            CutMix = false;
            AutoAugment = (Float)0;
            ColorCast = (Float)0;
            ColorAngle = 0;
            Distortion = (Float)0;
            Interpolation = Interpolations.Cubic;
            Scaling = (Float)10.0;
            Rotation = (Float)10.0;
		}

		public TrainingStrategy(Float epochs, UInt64 n, UInt64 d, UInt64 h, UInt64 w, UInt64 padD, UInt64 padH, UInt64 padW, Float momentum, Float beta2, Float gamma, Float l2penalty, Float dropout, bool horizontalFlip, bool verticalFlip, Float inputDropout, Float cutout, bool cutMix, Float autoAugment, Float colorCast, UInt64 colorAngle, Float distortion, Interpolations interpolation, Float scaling, Float rotation)
        {
            Epochs = epochs;
            N = n;
            D = d;
            H = h;
            W = w;
            PadD = padD;
            PadH = padH;
            PadW = padW;
            Momentum = momentum;
            Beta2 = beta2;
            Gamma = gamma;
            L2Penalty = l2penalty;
            Dropout = dropout;
            HorizontalFlip = horizontalFlip;
            VerticalFlip = verticalFlip;
            InputDropout = inputDropout;
            Cutout = cutout;
            CutMix = cutMix;
            AutoAugment = autoAugment;
            ColorCast = colorCast;
            ColorAngle = colorAngle;
            Distortion = distortion;
            Interpolation = interpolation;
            Scaling = scaling;
            Rotation = rotation;
        }
    };

    [StructLayout(LayoutKind.Sequential, CharSet = CharSet.Ansi)]
    public struct Stats
    {
        public Float Mean;
        public Float StdDev;
        public Float Min;
        public Float Max;

        public Stats()
        {
            Mean = (Float)0;
            StdDev = (Float)0;
            Min = (Float)0;
            Max = (Float)0;
        }

        public Stats(Float mean, Float stddev, Float min, Float max)
        {
            Mean = mean;
			StdDev = stddev;
            Min = min;
            Max = max;
        }
    };

    [StructLayout(LayoutKind.Sequential, CharSet = CharSet.Ansi)]
    struct CheckMsg
    {
        public UInt64 Row;
        public UInt64 Column;
        [MarshalAs(UnmanagedType.U1)]
        public bool Error;
        [MarshalAs(UnmanagedType.ByValTStr, SizeConst = 512)]
        public string Message;

        public CheckMsg(UInt64 row = 0, UInt64 column = 0, string message = "", bool error = true)
        {
            Row = row;
            Column = column;
            Message = message;
            Error = error;
        }
    };

    [StructLayout(LayoutKind.Sequential, CharSet = CharSet.Ansi)]
    struct ModelInfo
    {
        [MarshalAs(UnmanagedType.ByValTStr, SizeConst = 512)]
        public string Name;
        public Datasets Dataset;
        public Costs CostFunction;
        public UInt64 LayerCount;
        public UInt64 CostLayerCount;
        public UInt64 CostIndex;
        public UInt64 GroupIndex;
        public UInt64 LabelIndex;
        public UInt64 Hierarchies;
        public UInt64 TrainSamplesCount;
        public UInt64 TestSamplesCount;
        [MarshalAs(UnmanagedType.U1)]
        public bool DisableLocking;
        [MarshalAs(UnmanagedType.U1)]
        public bool MeanStdNormalization;
        [MarshalAs(UnmanagedType.ByValArray, ArraySubType = UnmanagedType.R4, SizeConst = 3)]
        public Float[] MeanTrainSet;
        [MarshalAs(UnmanagedType.ByValArray, ArraySubType = UnmanagedType.R4, SizeConst = 3)]
        public Float[] StdTrainSet;
    };

    [StructLayout(LayoutKind.Sequential, CharSet = CharSet.Ansi)]
    public struct TrainingInfo
    {
        public UInt64 TotalCycles;
        public UInt64 TotalEpochs;
        public UInt64 Cycle;
        public UInt64 Epoch;
        public UInt64 SampleIndex;
        public Float Rate;
        public Optimizers Optimizer;
        public Float Momentum;
        public Float Beta2;
        public Float Gamma;
        public Float L2Penalty;
        public Float Dropout;
        public UInt64 BatchSize;
        public UInt64 Height;
        public UInt64 Width;
        public UInt64 PadH;
        public UInt64 PadW;
        [MarshalAs(UnmanagedType.U1)]
        public bool HorizontalFlip;
        [MarshalAs(UnmanagedType.U1)]
        public bool VerticalFlip;
        public Float InputDropout;
        public Float Cutout;
        [MarshalAs(UnmanagedType.U1)]
        public bool CutMix;
        public Float AutoAugment;
        public Float ColorCast;
        public UInt64 ColorAngle;
        public Float Distortion;
        public Interpolations Interpolation;
        public Float Scaling;
        public Float Rotation;
        public Float AvgTrainLoss;
        public Float TrainErrorPercentage;
        public UInt64 TrainErrors;
        public Float AvgTestLoss;
        public Float TestErrorPercentage;
        public UInt64 TestErrors;
        public Float SampleSpeed;
        public States State;
        public TaskStates TaskState;
    };

    [StructLayout(LayoutKind.Sequential, CharSet = CharSet.Ansi)]
    public struct TestingInfo
    {
        public UInt64 TotalCycles;
        public UInt64 TotalEpochs;
        public UInt64 Cycle;
        public UInt64 Epoch;
        public UInt64 SampleIndex;
        public UInt64 BatchSize;
        public UInt64 Height;
        public UInt64 Width;
        public UInt64 PadH;
        public UInt64 PadW;
        public Float AvgTestLoss;
        public Float TestErrorPercentage;
        public UInt64 TestErrors;
        public Float SampleSpeed;
        public States State;
        public TaskStates TaskState;
    };

    [StructLayout(LayoutKind.Sequential, CharSet = CharSet.Ansi)]
    struct LayerInfo
    {
        [MarshalAs(UnmanagedType.ByValTStr, SizeConst = 512)]
        public string Name;
        [MarshalAs(UnmanagedType.ByValTStr, SizeConst = 2048)]
        public string Description;
        public LayerTypes LayerType;
        public Activations Activation;
        public Algorithms Algorithm;
        public ReduceOperations ReduceOperation;
        public Costs Cost;
        public UInt64 NeuronCount;
        public UInt64 WeightCount;
        public UInt64 BiasesCount;
        public UInt64 LayerIndex;
        public UInt64 InputsCount;
        public UInt64 C;
        public UInt64 D;
        public UInt64 H;
        public UInt64 W;
        public UInt64 PadD;
        public UInt64 PadH;
        public UInt64 PadW;
        public UInt64 KernelH;
        public UInt64 KernelW;
        public UInt64 StrideH;
        public UInt64 StrideW;
        public UInt64 DilationH;
        public UInt64 DilationW;
        public UInt64 Multiplier;
        public UInt64 Groups;
        public UInt64 Group;
        public UInt64 LocalSize;
        public Float Dropout;
        public Float LabelTrue;
        public Float LabelFalse;
        public Float Weight;
        public UInt64 GroupIndex;
        public UInt64 LabelIndex;
        public UInt64 InputC;
        public Float Alpha;
        public Float Beta;
        public Float K;
        public Float fH;
        public Float fW;
        public Float P;
        public Float Momentum;
        public Float Eps;
        [MarshalAs(UnmanagedType.U1)]
        public bool HasBias;
        [MarshalAs(UnmanagedType.U1)]
        public bool Scaling;
        [MarshalAs(UnmanagedType.U1)]
        public bool AcrossChannels;
        [MarshalAs(UnmanagedType.U1)]
        public bool Locked;
        [MarshalAs(UnmanagedType.U1)]
        public bool Lockable;
    };

    [StructLayout(LayoutKind.Sequential, CharSet = CharSet.Ansi)]
    struct CostInfo
    {
        public UInt64 TrainErrors;
        public Float TrainLoss;
        public Float AvgTrainLoss;
        public Float TrainErrorPercentage;
        public UInt64 TestErrors;
        public Float TestLoss;
        public Float AvgTestLoss;
        public Float TestErrorPercentage;
    };

    [StructLayout(LayoutKind.Sequential, CharSet = CharSet.Ansi)]
    public struct StatsInfo
    {
        public Stats NeuronsStats;
        public Stats WeightsStats;
        public Stats BiasesStats;
        public Float FPropLayerTime;
        public Float BPropLayerTime;
        public Float UpdateLayerTime;
        public Float FPropTime;
        public Float BPropTime;
        public Float UpdateTime;
        [MarshalAs(UnmanagedType.U1)]
        public bool Locked;
        [MarshalAs(UnmanagedType.ByValTStr, SizeConst = 2048)]
        public string Description;

        public StatsInfo()
        {
            NeuronsStats = new Stats();
            WeightsStats = new Stats();
            BiasesStats = new Stats();
            Description = "";
        }
    };

    [Serializable()]
    public enum DNNAlgorithms
    {
        Linear = 0,
        Nearest = 1
    };

    [Serializable()]
    public enum DNNReduceOperations
    {
        Avg = 0,
        Max = 1,
		Min = 2,
		Mul = 3,
		Sum = 4
    };

    [Serializable()]
    public enum DNNInterpolations
    {
        Cubic = 0,
        Linear = 1,
        Nearest = 2
    };

    [Serializable()]
    public enum DNNOptimizers
    {
        AdaBelief = 0,
        AdaBound = 1,
        AdaBoundW = 2,
        AdaDelta = 3,
        AdaGrad = 4,
        Adam = 5,
        Adamax = 6,
        AdamS = 7,
        AdamW = 8,
        AmsBound = 9,
        AmsBoundW = 10,
        DiffGrad = 11,
        NAG = 12,
        RMSProp = 13,
        SGD = 14,
        SGDMomentum = 15,
        SGDW = 16
    };

    [Serializable()]
    public enum DNNDatasets
    {
        cifar10 = 0,
        cifar100 = 1,
        fashionmnist = 2,
        mnist = 3,
        tinyimagenet = 4
    };


    [Serializable()]
    public enum DNNCosts
    {
        BinaryCrossEntropy = 0,
        CategoricalCrossEntropy = 1,
        MeanAbsoluteEpsError = 2,
        MeanAbsoluteError = 3,
        MeanSquaredError = 4,
        SmoothHinge = 5
    };

    [Serializable()]
    public enum DNNFillers
    {
        Constant = 0,
		HeNormal = 1,
		HeUniform = 2,
		LeCunNormal = 3,
		LeCunUniform = 4,
		Normal = 5,
		TruncatedNormal = 6,
		Uniform = 7,
		XavierNormal = 8,
		XavierUniform = 9
    };

    [Serializable()]
    public enum DNNFillerModes
    {
        Avg = 0,
        In = 1,
        Out = 2
    };

    [Serializable()]
    public enum DNNLayerTypes
    {
        Activation = 0,
		Add = 1,
		Average = 2,
		AvgPooling = 3,
		BatchNorm = 4,
		BatchNormActivation = 5,
		BatchNormActivationDropout = 6,
		BatchNormRelu = 7,
		ChannelSplit = 8,
		ChannelSplitRatioLeft = 9,
		ChannelSplitRatioRight = 10,
		ChannelZeroPad = 11,
		Concat = 12,
		Convolution = 13,
		ConvolutionTranspose = 14,
		Cost = 15,
		Dense = 16,
		DepthwiseConvolution = 17,
		Divide = 18,
		DropPathAdd = 19,
		Dropout = 20,
		GlobalAvgPooling = 21,
		GlobalMaxPooling = 22,
		GroupNorm = 23,
		Input = 24,
		LayerNorm = 25,
		LocalResponseNorm = 26,
		LogSoftmax = 27,
		Max = 28,
		MaxPooling = 29,
		Min = 30,
		Multiply = 31,
		PRelu = 32,
		Reduction = 33,
		Resampling = 34,
		Shuffle = 35,
		Softmax = 36,
		Substract = 37
    };

    [Serializable()]
    public enum DNNActivations
    {
        Abs = 0,
        ASinh = 1,
        BoundedRelu = 2,
        Clip = 3,
        ClipV2 = 4,         //
        Elu = 5,            //
        Exp = 6,            //
        GeluErf = 7,
        GeluTanh = 8,
        HardSigmoid = 9,
        HardSwish = 10,
        Linear = 11,
        Log = 12,
        LogSigmoid = 13,
        Mish = 14,
        Pow = 15,
        Relu = 16,          //
        Round = 17,
        Selu = 18,
        Sigmoid = 19,       //
        SoftPlus = 20,
        SoftRelu = 21,
        SoftSign = 22,
        Sqrt = 23,          //
        Square = 24,
        Swish = 25,
        Tanh = 26,          //
        TanhExp = 27
    };

    [Serializable()]
    public enum DNNStates
    {
        Idle = 0,
        NewEpoch = 1,
        Testing = 2,
        Training = 3,
        SaveWeights = 4,
        Completed = 5
    };

    [Serializable()]
    public enum DNNTaskStates
    {
        Paused = 0,
        Running = 1,
        Stopped = 2
    };

    [Serializable()]
    public class DNNStats
    {
        public Float Mean;
        public Float StdDev;
        public Float Min;
        public Float Max;

        public DNNStats(ref Stats stats)
        {
            Mean = stats.Mean;
            StdDev = stats.StdDev;
            Min = stats.Min;
            Max = stats.Max;
        }

        public DNNStats(Float mean, Float stddev, Float min, Float max)
        {
            Mean = mean;
            StdDev = stddev;
            Min = min;
            Max = max;
        }
    };

    [Serializable()]
    public class DNNCostLayer
    {
        public DNNCosts CostFunction;
        public UInt64 LayerIndex;
        public UInt64 GroupIndex;
        public UInt64 LabelIndex;
        public UInt64 ClassCount;
        public string Name;
        public Float Weight;
        public UInt64 TrainErrors;
        public Float TrainLoss;
        public Float AvgTrainLoss;
        public Float TrainErrorPercentage;
        public Float TrainAccuracy;
        public UInt64 TestErrors;
        public Float TestLoss;
        public Float AvgTestLoss;
        public Float TestErrorPercentage;
        public Float TestAccuracy;

        public DNNCostLayer(DNNCosts costFunction, UInt64 layerIndex, UInt64 groupIndex, UInt64 labelIndex, UInt64 classCount, string name, Float weight)
        {
            CostFunction = costFunction;
            LayerIndex = layerIndex;
            GroupIndex = groupIndex;
            LabelIndex = labelIndex;
            ClassCount = classCount;
            Name = name;
            Weight = weight;

            TrainErrors = 0;
            TrainLoss = (Float)0;
            AvgTrainLoss = (Float)0;
            TrainErrorPercentage = (Float)0;
            TrainAccuracy = (Float)0;

            TestErrors = 0;
            TestLoss = (Float)0;
            AvgTestLoss = (Float)0;
            TestErrorPercentage = (Float)0;
            TestAccuracy = (Float)0;
        }
    };

    [Serializable()]
    public class DNNTrainingRate : INotifyPropertyChanged
    {
        [field: NonSerializedAttribute()]
        public event PropertyChangedEventHandler? PropertyChanged;

        private DNNOptimizers optimizer = DNNOptimizers.NAG;
        private Float momentum = (Float)0.9;
        private Float beta2 = (Float)0.999;
        private Float l2Penalty = (Float)0.0005;
        private Float dropout = (Float)0;
        private Float eps = (Float)1E-08;
        private UInt64 n = 128;
        private UInt64 d = 1;
        private UInt64 h = 32;
        private UInt64 w = 32;
        private UInt64 padD = 0;
        private UInt64 padH = 4;
        private UInt64 padW = 4;
        private UInt64 cycles = 1;
        private UInt64 epochs = 200;
        private UInt64 epochMultiplier = 1;
        private Float maximumRate = (Float)0.05;
        private Float minimumRate = (Float)0.0001;
        private Float finalRate = (Float)0.1;
        private Float gamma = (Float)0.003;
        private UInt64 decayAfterEpochs = 1;
        private Float decayFactor = (Float)1;
        private bool horizontalFlip = false;
        private bool verticalFlip = false;
        private Float inputDropout = (Float)0;
        private Float cutout = (Float)0;
        private bool cutMix = false;
        private Float autoAugment = (Float)0;
        private Float colorCast = (Float)0;
        private UInt64 colorAngle = 0;
        private Float distortion = (Float)0;
        private DNNInterpolations interpolation = DNNInterpolations.Linear;
        private Float scaling = (Float)10;
        private Float rotation = (Float)12;

        public DNNOptimizers Optimizer
        {
            get { return optimizer; }
            set
            {
                if (value == optimizer)
                    return;

                optimizer = value;
                OnPropertyChanged(nameof(Optimizer));
            }
        }
        public Float Momentum
        {
            get { return momentum; }
            set
            {
                if (value == momentum)
                    return;
                if (value < (Float)0 || value > (Float)1)
                    throw new DataValidationException("This field is out of bounds [0-1]");

                momentum = value;
                OnPropertyChanged(nameof(Momentum));
            }
        }
        public Float Beta2
        {
            get { return beta2; }
            set
            {
                if (value == beta2)
                    return;
                if (value < (Float)0 || value > (Float)1)
                    throw new DataValidationException("This field is out of bounds [0-1]");

                beta2 = value;
                OnPropertyChanged(nameof(Beta2));
            }
        }
        public Float L2Penalty
        {
            get { return l2Penalty; }
            set
            {
                if (value == l2Penalty)
                    return;
                if (value < (Float)0 || value > (Float)1)
                    throw new DataValidationException("This field is out of bounds [0-1]");

                l2Penalty = value;
                OnPropertyChanged(nameof(L2Penalty));
            }
        }
        public Float Dropout
        {
            get { return dropout; }
            set
            {
                if (value == dropout)
                    return;
                if (value < (Float)0 || value > (Float)1)
                    throw new DataValidationException("This field is out of bounds [0-1]");

                dropout = value;
                OnPropertyChanged(nameof(Dropout));
            }
        }
        public Float Eps
        {
            get { return eps; }
            set
            {
                if (value == eps)
                    return;
                if (value < (Float)0 || value > (Float)1)
                    throw new DataValidationException("This field is out of bounds [0-1]");

                eps = value;
                OnPropertyChanged(nameof(Eps));
            }
        }
        public UInt64 N
        {
            get { return n; }
            set
            {
                if (value == n)
                    return;
                if (value == 0)
                    throw new DataValidationException("This field is not > 0");

                n = value;
                OnPropertyChanged(nameof(N));
            }
        }
        public UInt64 D
        {
            get { return d; }
            set
            {
                if (value == d)
                    return;
                if (value == 0)
                    throw new DataValidationException("This field is not > 0");

                d = value;
                OnPropertyChanged(nameof(D));
            }
        }
        public UInt64 H
        {
            get { return h; }
            set
            {
                if (value == h)
                    return;
                if (value == 0)
                    throw new DataValidationException("This field is not > 0");

                h = value;
                OnPropertyChanged(nameof(H));
            }
        }
        public UInt64 W
        {
            get { return w; }
            set
            {
                if (value == w)
                    return;
                if (value == 0)
                    throw new DataValidationException("This field is not > 0");

                w = value;
                OnPropertyChanged(nameof(W));
            }
        }
        public UInt64 PadD
        {
            get { return padD; }
            set
            {
                if (value == padD)
                    return;

                padD = value;
                OnPropertyChanged(nameof(PadD));
            }
        }
        public UInt64 PadH
        {
            get { return padH; }
            set
            {
                if (value == padH)
                    return;
                
                padH = value;
                OnPropertyChanged(nameof(PadH));
            }
        }
        public UInt64 PadW
        {
            get { return padW; }
            set
            {
                if (value == padW)
                    return;
                    
                padW = value;
                OnPropertyChanged(nameof(PadW));
            }
        }
        public UInt64 Cycles
        {
            get { return cycles; }
            set
            {
                if (value == cycles)
                    return;
                if (value == 0)
                    throw new DataValidationException("This field is not > 0");

                cycles = value;
                OnPropertyChanged(nameof(Cycles));
            }
        }
        public UInt64 Epochs
        {
            get { return epochs; }
            set
            {
                if (value == epochs)
                    return;
                if (value == 0)
                    throw new DataValidationException("This field is not > 0");

                epochs = value;
                OnPropertyChanged(nameof(Epochs));
            }
        }
        public UInt64 EpochMultiplier
        {
            get { return epochMultiplier; }
            set
            {
                if (value == epochMultiplier)
                    return;
                if (value == 0)
                    throw new DataValidationException("This field is not > 0");

                epochMultiplier = value;
                OnPropertyChanged(nameof(EpochMultiplier));
            }
        }
        public Float MaximumRate
        {
            get { return maximumRate; }
            set
            {
                if (value == maximumRate)
                    return;
                if (value < (Float)0 || value > (Float)1)
                    throw new DataValidationException("This field is out of bounds [0-1]");

                maximumRate = value;
                OnPropertyChanged(nameof(MaximumRate));
            }
        }
        public Float MinimumRate
        {
            get { return minimumRate; }
            set
            {
                if (value == minimumRate)
                    return;
                if (value < (Float)0 || value > (Float)1)
                    throw new DataValidationException("This field is out of bounds [0-1]");

                minimumRate = value;
                OnPropertyChanged(nameof(MinimumRate));
            }
        }
        public Float FinalRate
        {
            get { return finalRate; }
            set
            {
                if (value == finalRate)
                    return;
                if (value < (Float)0 || value > (Float)1)
                    throw new DataValidationException("This field is out of bounds [0-1]");

                finalRate = value;
                OnPropertyChanged(nameof(FinalRate));
            }
        }
        public Float Gamma
        {
            get { return gamma; }
            set
            {
                if (value == gamma)
                    return;
                if (value < (Float)0 || value > (Float)1)
                    throw new DataValidationException("This field is out of bounds [0-1]");

                gamma = value;
                OnPropertyChanged(nameof(Gamma));
            }
        }
        public UInt64 DecayAfterEpochs
        {
            get { return decayAfterEpochs; }
            set
            {
                if (value == decayAfterEpochs)
                    return;
                if (value == 0)
                    throw new DataValidationException("This field is not > 0");

                decayAfterEpochs = value;
                OnPropertyChanged(nameof(DecayAfterEpochs));
            }
        }
        public Float DecayFactor
        {
            get { return decayFactor; }
            set
            {
                if (value == decayFactor)
                    return;
                if (value < (Float)0 || value > (Float)1)
                    throw new DataValidationException("This field is out of bounds [0-1]");

                decayFactor = value;
                OnPropertyChanged(nameof(DecayFactor));
            }
        }
        public bool HorizontalFlip
        {
            get { return horizontalFlip; }
            set
            {
                if (value == horizontalFlip)
                    return;

                horizontalFlip = value;
                OnPropertyChanged(nameof(HorizontalFlip));
            }
        }
        public bool VerticalFlip
        {
            get { return verticalFlip; }
            set
            {
                if (value == verticalFlip)
                    return;

                verticalFlip = value;
                OnPropertyChanged(nameof(VerticalFlip));
            }
        }
        public Float InputDropout
        {
            get { return inputDropout; }
            set
            {
                if (value == inputDropout)
                    return;
                if (value < (Float)0 || value > (Float)1)
                    throw new DataValidationException("This field is out of bounds [0-1]");

                inputDropout = value;
                OnPropertyChanged(nameof(InputDropout));
            }
        }
        public Float Cutout
        {
            get { return cutout; }
            set
            {
                if (value == cutout)
                    return;
                if (value < (Float)0 || value > (Float)1)
                    throw new DataValidationException("This field is out of bounds [0-1]");

                cutout = value;
                OnPropertyChanged(nameof(Cutout));
            }
        }
        public bool CutMix
        {
            get { return cutMix; }
            set
            {
                if (value == cutMix)
                    return;

                cutMix = value;
                OnPropertyChanged(nameof(CutMix));
            }
        }
        public Float AutoAugment
        {
            get { return autoAugment; }
            set
            {
                if (value == autoAugment)
                    return;
                if (value < (Float)0 || value > (Float)1)
                    throw new DataValidationException("This field is out of bounds [0-1]");

                autoAugment = value;
                OnPropertyChanged(nameof(AutoAugment));
            }
        }
        public Float ColorCast
        {
            get { return colorCast; }
            set
            {
                if (value == colorCast)
                    return;
                if (value < (Float)0 || value > (Float)1)
                    throw new DataValidationException("This field is out of bounds [0-1]");
                colorCast = value;
                OnPropertyChanged(nameof(ColorCast));
            }
        }
        public UInt64 ColorAngle
        {
            get { return colorAngle; }
            set
            {
                if (value == colorAngle)
                    return;
                if (value > (Float)360)
                    throw new DataValidationException("This field is out of bounds [0-360]");

                colorAngle = value;
                OnPropertyChanged(nameof(ColorAngle));
            }
        }
        public Float Distortion
        {
            get { return distortion; }
            set
            {
                if (value == distortion)
                    return;
                if(value < (Float)0 || value > (Float)1)
                    throw new DataValidationException("This field is out of bounds [0-1]");

                distortion = value;
                OnPropertyChanged(nameof(Distortion));
            }
        }
        public DNNInterpolations Interpolation
        {
            get { return interpolation; }
            set
            {
                if (value == interpolation)
                    return;

                interpolation = value;
                OnPropertyChanged(nameof(Interpolation));
            }
        }
        public Float Scaling
        {
            get { return scaling; }
            set
            {
                if (value == scaling)
                    return;
                if (value <= (Float)0 || value > (Float)200)
                    throw new DataValidationException("This field is out of bounds [0-200]");

                scaling = value;
                OnPropertyChanged(nameof(Scaling));
            }
        }
        public Float Rotation
        {
            get { return rotation; }
            set
            {
                if (value == rotation)
                    return;
                if (value < (Float)0 || value > (Float)360)
                    throw new DataValidationException("This field is out of bounds [0-360]");

                rotation = value;
                OnPropertyChanged(nameof(Rotation));
            }

        }

        public DNNTrainingRate()
        {
            optimizer = DNNOptimizers.NAG;
            momentum = (Float)0.9;
            beta2 = (Float)0.999;
            l2Penalty = (Float)0.0005;
            dropout = 0;
            eps = (Float)1E-08;
            n = 128;
            d = 1;
            h = 32;
            w = 32;
            padD = 0;
            padH = 4;
            padW = 4;
            cycles = 1;
            epochs = 200;
            epochMultiplier = 1;
            maximumRate = (Float)0.05;
            minimumRate = (Float)0.0001;
            finalRate = (Float)0.1;
            gamma = (Float)0.003;
            decayAfterEpochs = 1;
            decayFactor = 1;
            horizontalFlip = true;
            verticalFlip = false;
            inputDropout = 0;
            cutout = 0;
            cutMix = false;
            autoAugment = 0;
            colorCast = 0;
            colorAngle = 16;
            distortion = 0;
            interpolation = DNNInterpolations.Linear;
            scaling = 10;
            rotation = 12;
        }

        public DNNTrainingRate(DNNOptimizers optimizer, Float momentum, Float beta2, Float l2penalty, Float dropout, Float eps, UInt64 n, UInt64 d, UInt64 h, UInt64 w, UInt64 padD, UInt64 padH, UInt64 padW, UInt64 cycles, UInt64 epochs, UInt64 epochMultiplier, Float maximumRate, Float minimumRate, Float finalRate, Float gamma, UInt64 decayAfterEpochs, Float decayFactor, bool horizontalFlip, bool verticalFlip, Float inputDropout, Float cutout, bool cutMix, Float autoAugment, Float colorCast, UInt64 colorAngle, Float distortion, DNNInterpolations interpolation, Float scaling, Float rotation)
        {
            Optimizer = optimizer;
            Momentum = momentum;
            Beta2 = beta2;
            L2Penalty = l2penalty;
            Dropout = dropout;
            Eps = eps;
            N = n;
            D = d;
            H = h;
            W = w;
            PadD = padD;
            PadH = padH;
            PadW = padW;
            Cycles = cycles;
            Epochs = epochs;
            EpochMultiplier = epochMultiplier;
            MaximumRate = maximumRate;
            MinimumRate = minimumRate;
            FinalRate = finalRate;
            Gamma = gamma;
            DecayAfterEpochs = decayAfterEpochs;
            DecayFactor = decayFactor;
            HorizontalFlip = horizontalFlip;
            VerticalFlip = verticalFlip;
            InputDropout = inputDropout;
            Cutout = cutout;
            CutMix = cutMix;
            AutoAugment = autoAugment;
            ColorCast = colorCast;
            ColorAngle = colorAngle;
            Distortion = distortion;
            Interpolation = interpolation;
            Scaling = scaling;
            Rotation = rotation;
        }

        protected virtual void OnPropertyChanged([CallerMemberName] string? propertyName = null)
        {
            PropertyChanged?.Invoke(this, new PropertyChangedEventArgs(propertyName));
        }
    };

    [Serializable()]
    public class DNNTrainingStrategy : INotifyPropertyChanged
    {
        [field: NonSerializedAttribute()]
        public virtual event PropertyChangedEventHandler? PropertyChanged;

        private Float epochs = (Float)1;
        private UInt64 n = 128;
        private UInt64 d = 1;
        private UInt64 h = 32;
        private UInt64 w = 32;
        private UInt64 padD = 0;
        private UInt64 padH = 4;
        private UInt64 padW = 4;
        private Float momentum = (Float)0.9;
        private Float beta2 = (Float)0.999;
        private Float gamma = (Float)0.003;
        private Float l2Penalty = (Float)0.0005;
        private Float dropout = (Float)0;
        private bool horizontalFlip = false;
        private bool verticalFlip = false;
        private Float inputDropout = (Float)0;
        private Float cutout = (Float)0;
        private bool cutMix = false;
        private Float autoAugment = (Float)0;
        private Float colorCast = (Float)0;
        private UInt64 colorAngle = 0;
        private Float distortion = (Float)0;
        private DNNInterpolations interpolation = DNNInterpolations.Linear;
        private Float scaling = (Float)10;
        private Float rotation = (Float)12;

        public Float Epochs
        {
            get { return epochs; }
            set
            {
                if (value == epochs || value <= 0 || value > 1)
                    return;

                epochs = value;
                OnPropertyChanged(nameof(Epochs));
            }
        }
        public UInt64 N
        {
            get { return n; }
            set
            {
                if (value == n || value == 0)
                    return;

                n = value;
                OnPropertyChanged(nameof(N));
            }
        }
        public UInt64 D
        {
            get { return d; }
            set
            {
                if (value == d || value == 0)
                    return;

                d = value;
                OnPropertyChanged(nameof(D));
            }
        }
        public UInt64 H
        {
            get { return h; }
            set
            {
                if (value == h || value == 0)
                    return;

                h = value;
                OnPropertyChanged(nameof(H));
            }
        }
        public UInt64 W
        {
            get { return w; }
            set
            {
                if (value == w || value == 0)
                    return;

                w = value;
                OnPropertyChanged(nameof(W));
            }
        }
        public UInt64 PadD
        {
            get { return padD; }
            set
            {
                if (value == padD)
                    return;

                padD = value;
                OnPropertyChanged(nameof(PadD));
            }
        }
        public UInt64 PadH
        {
            get { return padH; }
            set
            {
                if (value == padH)
                    return;

                padH = value;
                OnPropertyChanged(nameof(PadH));
            }
        }
        public UInt64 PadW
        {
            get { return padW; }
            set
            {
                if (value == padW)
                    return;

                padW = value;
                OnPropertyChanged(nameof(PadW));
            }
        }
        public Float Momentum
        {
            get { return momentum; }
            set
            {
                if (value == momentum || value < (Float)0 || value > (Float)1)
                    return;

                momentum = value;
                OnPropertyChanged(nameof(Momentum));
            }
        }
        public Float Beta2
        {
            get { return beta2; }
            set
            {
                if (value == beta2 || value < (Float)0 || value > (Float)1)
                    return;

                beta2 = value;
                OnPropertyChanged(nameof(Beta2));
            }
        }
        public Float Gamma
        {
            get { return gamma; }
            set
            {
                if (value == gamma || value < (Float)0 || value > (Float)1)
                    return;

                gamma = value;
                OnPropertyChanged(nameof(Gamma));
            }
        }
        public Float L2Penalty
        {
            get { return l2Penalty; }
            set
            {
                if (value == l2Penalty || value < (Float)0 || value > (Float)1)
                    return;

                l2Penalty = value;
                OnPropertyChanged(nameof(L2Penalty));
            }
        }
        public Float Dropout
        {
            get { return dropout; }
            set
            {
                if (value == dropout || value < (Float)0 || value > (Float)1)
                    return;

                dropout = value;
                OnPropertyChanged(nameof(Dropout));
            }
        }
        public bool HorizontalFlip
        {
            get { return horizontalFlip; }
            set
            {
                if (value == horizontalFlip)
                    return;

                horizontalFlip = value;
                OnPropertyChanged(nameof(HorizontalFlip));
            }
        }
        public bool VerticalFlip
        {
            get { return verticalFlip; }
            set
            {
                if (value == verticalFlip)
                    return;

                verticalFlip = value;
                OnPropertyChanged(nameof(VerticalFlip));
            }
        }
        public Float InputDropout
        {
            get { return inputDropout; }
            set
            {
                if (value == inputDropout || value < (Float)0 || value > (Float)1)
                    return;

                inputDropout = value;
                OnPropertyChanged(nameof(InputDropout));
            }
        }
        public Float Cutout
        {
            get { return cutout; }
            set
            {
                if (value == cutout || value < (Float)0 || value > (Float)1)
                    return;

                cutout = value;
                OnPropertyChanged(nameof(Cutout));
            }
        }
        public bool CutMix
        {
            get { return cutMix; }
            set
            {
                if (value == cutMix)
                    return;

                cutMix = value;
                OnPropertyChanged(nameof(CutMix));
            }
        }
        public Float AutoAugment
        {
            get { return autoAugment; }
            set
            {
                if (value == autoAugment || value < (Float)0 || value > (Float)1)
                    return;

                autoAugment = value;
                OnPropertyChanged(nameof(AutoAugment));
            }
        }
        public Float ColorCast
        {
            get { return colorCast; }
            set
            {
                if (value == colorCast || value < (Float)0 || value > (Float)1)
                    return;

                colorCast = value;
                OnPropertyChanged(nameof(ColorCast));
            }
        }
        public UInt64 ColorAngle
        {
            get { return colorAngle; }
            set
            {
                if (value == colorAngle || value < (Float)0 || value > (Float)360)
                    return;

                colorAngle = value;
                OnPropertyChanged(nameof(ColorAngle));
            }
        }
        public Float Distortion
        {
            get { return distortion; }
            set
            {
                if (value == distortion || value < (Float)0 || value > (Float)1)
                    return;

                distortion = value;
                OnPropertyChanged(nameof(Distortion));
            }
        }
        public DNNInterpolations Interpolation
        {
            get { return interpolation; }
            set
            {
                if (value == interpolation)
                    return;

                interpolation = value;
                OnPropertyChanged(nameof(Interpolation));

            }
        }
        public Float Scaling
        {
            get { return scaling; }
            set
            {
                if (value == scaling || value <= (Float)0 || value > (Float)200)
                    return;

                scaling = value;
                OnPropertyChanged(nameof(Scaling));
            }
        }
        public Float Rotation

        {
            get { return rotation; }
            set
            {
                if (value == rotation || value < (Float)0 || value > (Float)360)
                    return;

                rotation = value;
                OnPropertyChanged(nameof(Rotation));
            }
        }

        public DNNTrainingStrategy()
        {
            epochs = (Float)1;
            n = 128;
            d = 1;
            h = 32;
            w = 32;
            padD = 0;
            padH = 4;
            padW = 4;
            momentum = (Float)0.9;
            beta2 = (Float)0.999;
            gamma = (Float)0.003;
            l2Penalty = (Float)0.0005;
            dropout = (Float)0;
            horizontalFlip = true;
            verticalFlip = false;
            inputDropout = (Float)0;
            cutout = (Float)0;
            cutMix = false;
            autoAugment = (Float)0;
            colorCast = (Float)0;
            colorAngle = 16;
            distortion = (Float)0;
            interpolation = DNNInterpolations.Linear;
            scaling = (Float)10;
            rotation = (Float)12;
        }

        public DNNTrainingStrategy(Float epochs, UInt64 n, UInt64 d, UInt64 h, UInt64 w, UInt64 padD, UInt64 padH, UInt64 padW, Float momentum, Float beta2, Float gamma, Float l2penalty, Float dropout, bool horizontalFlip, bool verticalFlip, Float inputDropout, Float cutout, bool cutMix, Float autoAugment, Float colorCast, UInt64 colorAngle, Float distortion, DNNInterpolations interpolation, Float scaling, Float rotation)
        {
            Epochs = epochs;
            N = n;
            D = d;
            H = h;
            W = w;
            PadD = padD;
            PadH = padH;
            PadW = padW;
            Momentum = momentum;
            Beta2 = beta2;
            Gamma = gamma;
            L2Penalty = l2penalty;
            Dropout = dropout;
            HorizontalFlip = horizontalFlip;
            VerticalFlip = verticalFlip;
            InputDropout = inputDropout;
            Cutout = cutout;
            CutMix = cutMix;
            AutoAugment = autoAugment;
            ColorCast = colorCast;
            ColorAngle = colorAngle;
            Distortion = distortion;
            Interpolation = interpolation;
            Scaling = scaling;
            Rotation = rotation;
        }

        protected virtual void OnPropertyChanged([CallerMemberName] string? propertyName = null)
        {
            PropertyChanged?.Invoke(this, new PropertyChangedEventArgs(propertyName));
        }
    };

    [Serializable()]
    [CsvRecord]
    public partial class DNNTrainingResult : INotifyPropertyChanged
    {
        [field: NonSerializedAttribute()]
        public virtual event PropertyChangedEventHandler? PropertyChanged;

        public UInt64 Cycle
        {
            get { return cycle; }
            set
            {
                if (value == cycle)
                    return;

                cycle = value;
                OnPropertyChanged(nameof(Cycle));
            }
        }
        public UInt64 Epoch
        {
            get { return epoch; }
            set
            {
                if (value == epoch)
                    return;

                epoch = value;
                OnPropertyChanged(nameof(Epoch));
            }
        }
        public UInt64 GroupIndex
        {
            get { return groupIndex; }
            set
            {
                if (value == groupIndex)
                    return;

                groupIndex = value;
                OnPropertyChanged(nameof(GroupIndex));
            }
        }
        public UInt64 CostIndex
        {
            get { return costIndex; }
            set
            {
                if (value == costIndex)
                    return;

                costIndex = value;
                OnPropertyChanged(nameof(CostIndex));
            }
        }
        public string? CostName
        {
            get { return costName; }
            set
            {
                if (value == costName)
                    return;

                costName = value;
                OnPropertyChanged(nameof(CostName));
            }
        }
        public UInt64 N
        {
            get { return n; }
            set
            {
                if (value == n || value == 0)
                    return;

                n = value;
                OnPropertyChanged(nameof(N));
            }
        }
        public UInt64 D
        {
            get { return d; }
            set
            {
                if (value == d || value == 0)
                    return;

                d = value;
                OnPropertyChanged(nameof(D));
            }
        }
        public UInt64 H
        {
            get { return h; }
            set
            {
                if (value == h || value == 0)
                    return;

                h = value;
                OnPropertyChanged(nameof(H));
            }
        }
        public UInt64 W
        {
            get { return w; }
            set
            {
                if (value == w || value == 0)
                    return;

                w = value;
                OnPropertyChanged(nameof(W));
            }
        }
        public UInt64 PadD
        {
            get { return padD; }
            set
            {
                if (value == padD)
                    return;

                padD = value;
                OnPropertyChanged(nameof(PadD));
            }
        }
        public UInt64 PadH
        {
            get { return padH; }
            set
            {
                if (value == padH)
                    return;

                padH = value;
                OnPropertyChanged(nameof(PadH));
            }
        }
        public UInt64 PadW
        {
            get { return padW; }
            set
            {
                if (value == padW)
                    return;

                padW = value;
                OnPropertyChanged(nameof(PadW));
            }
        }
        public DNNOptimizers Optimizer
        {
            get { return optimizer; }
            set
            {
                if (value == optimizer)
                    return;

                optimizer = value;
                OnPropertyChanged(nameof(Optimizer));
            }
        }
        public Float Rate
        {
            get { return rate; }
            set
            {
                if (value == rate)
                    return;

                rate = value;
                OnPropertyChanged(nameof(Rate));
            }
        }
        public Float Eps
        {
            get { return eps; }
            set
            {
                if (value == eps || value < (Float)0 || value > (Float)1)
                    return;

                eps = value;
                OnPropertyChanged(nameof(Eps));
            }
        }
        public Float Momentum
        {
            get { return momentum; }
            set
            {
                if (value == momentum || value < (Float)0 || value > (Float)1)
                    return;

                momentum = value;
                OnPropertyChanged(nameof(Momentum));
            }
        }
        public Float Beta2
        {
            get { return beta2; }
            set
            {
                if (value == beta2 || value < (Float)0 || value > (Float)1)
                    return;

                beta2 = value;
                OnPropertyChanged(nameof(Beta2));
            }
        }
        public Float Gamma
        {
            get { return gamma; }
            set
            {
                if (value == gamma || value < (Float)0 || value > (Float)1)
                    return;

                gamma = value;
                OnPropertyChanged(nameof(Gamma));
            }
        }
        public Float L2Penalty
        {
            get { return l2Penalty; }
            set
            {
                if (value == l2Penalty || value < (Float)0 || value > (Float)1)
                    return;

                l2Penalty = value;
                OnPropertyChanged(nameof(L2Penalty));
            }
        }
        public Float Dropout
        {
            get { return dropout; }
            set
            {
                if (value == dropout || value < (Float)0 || value > (Float)1)
                    return;

                dropout = value;
                OnPropertyChanged(nameof(Dropout));
            }
        }
        public Float InputDropout
        {
            get { return inputDropout; }
            set
            {
                if (value == inputDropout || value < (Float)0 || value > (Float)1)
                    return;

                inputDropout = value;
                OnPropertyChanged(nameof(InputDropout));
            }
        }
        public Float Cutout
        {
            get { return cutout; }
            set
            {
                if (value == cutout || value < (Float)0 || value > (Float)1)
                    return;

                cutout = value;
                OnPropertyChanged(nameof(Cutout));
            }
        }
        public bool CutMix
        {
            get { return cutMix; }
            set
            {
                if (value == cutMix)
                    return;

                cutMix = value;
                OnPropertyChanged(nameof(CutMix));
            }
        }
        public Float AutoAugment
        {
            get { return autoAugment; }
            set
            {
                if (value == autoAugment || value < (Float)0 || value > (Float)1)
                    return;

                autoAugment = value;
                OnPropertyChanged(nameof(AutoAugment));
            }
        }
        public bool HorizontalFlip
        {
            get { return horizontalFlip; }
            set
            {
                if (value == horizontalFlip)
                    return;

                horizontalFlip = value;
                OnPropertyChanged(nameof(HorizontalFlip));
            }
        }
        public bool VerticalFlip
        {
            get { return verticalFlip; }
            set
            {
                if (value == verticalFlip)
                    return;

                verticalFlip = value;
                OnPropertyChanged(nameof(VerticalFlip));
            }
        }
        public Float ColorCast
        {
            get { return colorCast; }
            set
            {
                if (value == colorCast || value < (Float)0 || value > (Float)1)
                    return;

                colorCast = value;
                OnPropertyChanged(nameof(ColorCast));
            }
        }
        public UInt64 ColorAngle
        {
            get { return colorAngle; }
            set
            {
                if (value == colorAngle || value > (Float)360)
                    return;

                colorAngle = value;
                OnPropertyChanged(nameof(ColorAngle));
            }
        }
        public Float Distortion
        {
            get { return distortion; }
            set
            {
                if (value == distortion || value < (Float)0 || value > (Float)1)
                    return;

                distortion = value;
                OnPropertyChanged(nameof(Distortion));
            }
        }
        public DNNInterpolations Interpolation
        {
            get { return interpolation; }
            set
            {
                if (value == interpolation)
                    return;

                interpolation = value;
                OnPropertyChanged(nameof(Interpolation));
            }
        }
        public Float Scaling
        {
            get { return scaling; }
            set
            {
                if (value == scaling || value <= (Float)0 || value > (Float)200)
                    return;

                scaling = value;
                OnPropertyChanged(nameof(Scaling));
            }
        }
        public Float Rotation
        {
            get { return rotation; }
            set
            {
                if (value == rotation || value < (Float)0 || value > (Float)360)
                    return;

                rotation = value;
                OnPropertyChanged(nameof(Rotation));
            }
        }
        public Float AvgTrainLoss
        {
            get { return avgTrainLoss; }
            set
            {
                if (value == avgTrainLoss)
                    return;

                avgTrainLoss = value;
                OnPropertyChanged(nameof(AvgTrainLoss));
            }
        }
        public UInt64 TrainErrors
        {
            get { return trainErrors; }
            set
            {
                if (value == trainErrors)
                    return;

                trainErrors = value;
                OnPropertyChanged(nameof(TrainErrors));
            }
        }
        public Float TrainErrorPercentage
        {
            get { return trainErrorPercentage; }
            set
            {
                if (value == trainErrorPercentage)
                    return;

                trainErrorPercentage = value;
                OnPropertyChanged(nameof(TrainErrorPercentage));
            }
        }
        public Float TrainAccuracy
        {
            get { return trainAccuracy; }
            set
            {
                if (value == trainAccuracy)
                    return;

                trainAccuracy = value;
                OnPropertyChanged(nameof(TrainAccuracy));
            }
        }
        public Float AvgTestLoss
        {
            get { return avgTestLoss; }
            set
            {
                if (value == avgTestLoss)
                    return;

                avgTestLoss = value;
                OnPropertyChanged(nameof(AvgTestLoss));
            }
        }
        public UInt64 TestErrors
        {
            get { return testErrors; }
            set
            {
                if (value == testErrors)
                    return;

                testErrors = value;
                OnPropertyChanged(nameof(TestErrors));
            }
        }
        public Float TestErrorPercentage
        {
            get { return testErrorPercentage; }
            set
            {
                if (value == testErrorPercentage)
                    return;

                testErrorPercentage = value;
                OnPropertyChanged(nameof(TestErrorPercentage));
            }
        }
        public Float TestAccuracy
        {
            get { return testAccuracy; }
            set
            {
                if (value == testAccuracy)
                    return;

                testAccuracy = value;
                OnPropertyChanged(nameof(TestAccuracy));
            }
        }
        public long ElapsedMilliSeconds
        {
            get { return elapsedMilliSeconds; }
            set
            {
                if (value == elapsedMilliSeconds)
                    return;

                elapsedMilliSeconds = value;
                OnPropertyChanged(nameof(ElapsedMilliSeconds));
            }
        }
        public TimeSpan ElapsedTime
        {
            get { return elapsedTime; }
            set
            {
                if (value == elapsedTime)
                    return;

                elapsedTime = value;
                OnPropertyChanged(nameof(ElapsedTime));
            }
        }

        public DNNTrainingResult() 
        { 
        }

        public DNNTrainingResult(UInt64 cycle, UInt64 epoch, UInt64 groupIndex, UInt64 costIndex, string costName, UInt64 n, UInt64 d, UInt64 h, UInt64 w, UInt64 padD, UInt64 padH, UInt64 padW, DNNOptimizers optimizer, Float rate, Float eps, Float momentum, Float beta2, Float gamma, Float l2Penalty, Float dropout, Float inputDropout, Float cutout, bool cutMix, Float autoAugment, bool horizontalFlip, bool verticalFlip, Float colorCast, UInt64 colorAngle, Float distortion, DNNInterpolations interpolation, Float scaling, Float rotation, Float avgTrainLoss, UInt64 trainErrors, Float trainErrorPercentage, Float trainAccuracy, Float avgTestLoss, UInt64 testErrors, Float testErrorPercentage, Float testAccuracy, long elapsedMilliSeconds, TimeSpan elapsedTime)
        {
            Cycle = cycle;
            Epoch = epoch;
            GroupIndex = groupIndex;
            CostIndex = costIndex;
            CostName = costName;
            N = n;
            D = d;
            H = h;
            W = w;
            PadD = padD;
            PadH = padH;
            PadW = padW;
            Optimizer = optimizer;
            Rate = rate;
            Eps = eps;
            Momentum = momentum;
            Beta2 = beta2;
            Gamma = gamma;
            L2Penalty = l2Penalty;
            Dropout = dropout;
            InputDropout = inputDropout;
            Cutout = cutout;
            CutMix = cutMix;
            AutoAugment = autoAugment;
            HorizontalFlip = horizontalFlip;
            VerticalFlip = verticalFlip;
            ColorCast = colorCast;
            ColorAngle = colorAngle;
            Distortion = distortion;
            Interpolation = interpolation;
            Scaling = scaling;
            Rotation = rotation;
            AvgTrainLoss = avgTrainLoss;
            TrainErrors = trainErrors;
            TrainErrorPercentage = trainErrorPercentage;
            TrainAccuracy = trainAccuracy;
            AvgTestLoss = avgTestLoss;
            TestErrors = testErrors;
            TestErrorPercentage = testErrorPercentage;
            TestAccuracy = testAccuracy;
            ElapsedMilliSeconds = elapsedMilliSeconds;
            ElapsedTime = elapsedTime;
        }

        private UInt64 cycle;
        private UInt64 epoch;
        private UInt64 groupIndex;
        private UInt64 costIndex;
        private string? costName;
        private UInt64 n;
        private UInt64 d;
        private UInt64 h;
        private UInt64 w;
        private UInt64 padD;
        private UInt64 padH;
        private UInt64 padW;
        private DNNOptimizers optimizer;
        private Float rate;
        private Float eps;
        private Float momentum;
        private Float beta2;
        private Float gamma;
        private Float l2Penalty;
        private Float dropout;
        private Float inputDropout;
        private Float cutout;
        private bool cutMix;
        private Float autoAugment;
        private bool horizontalFlip;
        private bool verticalFlip;
        private Float colorCast;
        private UInt64 colorAngle;
        private Float distortion;
        private DNNInterpolations interpolation;
        private Float scaling;
        private Float rotation;
        private Float avgTrainLoss;
        private UInt64 trainErrors;
        private Float trainErrorPercentage;
        private Float trainAccuracy;
        private Float avgTestLoss;
        private UInt64 testErrors;
        private Float testErrorPercentage;
        private Float testAccuracy;
        private long elapsedMilliSeconds;
        private TimeSpan elapsedTime;

        protected virtual void OnPropertyChanged([CallerMemberName] string? propertyName = null)
        {
            PropertyChanged?.Invoke(this, new PropertyChangedEventArgs(propertyName));
        }
    };

    [Serializable()]
    public struct DNNCheckMsg(UInt64 row, UInt64 column, string message, bool error, string definition)
    {
        public UInt64 Row = row;
        public UInt64 Column = column;
        public bool Error = error;
        public string Message = message;
        public string Definition = definition;
    };

    [Serializable()]
    public class DNNLayerInfo : INotifyPropertyChanged
    {
        [field: NonSerializedAttribute()]
        public virtual event PropertyChangedEventHandler? PropertyChanged;

        private string name;
        private string description;
        private DNNLayerTypes layerType;
        private DNNActivations activation;
        private DNNCosts cost;
        private System.Collections.Generic.List<UInt64> inputs;
        private System.Collections.Generic.List<string> inputsNames;
        private Avalonia.Media.Imaging.WriteableBitmap weightsSnapshot;
        private bool lockable;
        private bool? lockUpdate = false;
        private bool isNormLayer;
        private bool hasBias;
        private bool mirrorPad;
        private bool randomCrop;
        private bool scaling;
        private bool acrossChannels;
        private int weightsSnapshotX;
        private int weightsSnapshotY;
        private UInt64 inputCount;
        private UInt64 layerIndex;
        private UInt64 neuronCount;
        private UInt64 c;
        private UInt64 d;
        private UInt64 w;
        private UInt64 h;
        private UInt64 kernelH;
        private UInt64 kernelW;
        private UInt64 dilationH;
        private UInt64 dilationW;
        private UInt64 strideH;
        private UInt64 strideW;
        private UInt64 padD;
        private UInt64 padH;
        private UInt64 padW;
        private UInt64 multiplier;
        private UInt64 groups;
        private UInt64 group;
        private UInt64 localSize;
        private UInt64 weightCount;
        private UInt64 biasCount;
        private UInt64 groupSize;
        private UInt64 inputC;
        private UInt64 groupIndex;
        private UInt64 labelIndex;
        private Float dropout;
        private Float cutout;
        private DNNStats neuronsStats;
        private DNNStats weightsStats;
        private DNNStats biasesStats;
        private Float weight;
        private Float alpha;
        private Float beta;
        private Float k;
        private Float p;
        private Float momentum;
        private Float eps;
        private DNNReduceOperations reduceOperation;
        private DNNAlgorithms algorithm;
        private Float factorH;
        private Float factorW;
        private Float fPropLayerTime;
        private Float bPropLayerTime;
        private Float updateLayerTime;

        public string Name
        {
            get { return name; }
            set
            {
                if (value == name)
                    return;

                name = value;
                OnPropertyChanged(nameof(Name));
            }
        }
        public string Description
        {
            get { return description; }
            set
            {
                if (value == description)
                    return;

                description = value;
                OnPropertyChanged(nameof(Description));
            }
        }
        public DNNLayerTypes LayerType
        {
            get { return layerType; }
            set
            {
                if (value == layerType)
                    return;

                layerType = value;
                OnPropertyChanged(nameof(LayerType));
            }
        }
        public DNNActivations Activation
        {
            get { return activation; }
            set
            {
                if (value == activation)
                    return;

                activation = value;
                OnPropertyChanged(nameof(Activation));
            }
        }
        public DNNCosts Cost
        {
            get { return cost; }
            set
            {
                if (value == cost)
                    return;

                cost = value;
                OnPropertyChanged(nameof(Cost));
            }
        }
        public System.Collections.Generic.List<UInt64> Inputs
        {
            get { return inputs; }
            set
            {
                if (value == inputs)
                    return;

                inputs = value;
                OnPropertyChanged(nameof(Inputs));
            }
        }
        public System.Collections.Generic.List<string> InputsNames
        {
            get { return inputsNames; }
            set
            {
                if (value == inputsNames)
                    return;

                inputsNames = value;
                OnPropertyChanged(nameof(InputsNames));
            }
        }
        public Avalonia.Media.Imaging.WriteableBitmap WeightsSnapshot
        {
            get { return weightsSnapshot; }
            set
            {
                if (value == weightsSnapshot)
                    return;

                weightsSnapshot = value;
                OnPropertyChanged(nameof(WeightsSnapshot));
            }
        }
        public bool Lockable
        {
            get { return lockable; }
            set
            {
                if (value == lockable)
                    return;

                lockable = value;
                OnPropertyChanged(nameof(Lockable));
            }
        }
        public bool? LockUpdate
        {
            get { return lockUpdate; }
            set
            {
                if (value.Equals(lockUpdate))
                    return;

                lockUpdate = value;
                OnPropertyChanged(nameof(LockUpdate));
            }
        }
        public bool IsNormLayer
        {
            get { return isNormLayer; }
            set
            {
                if (value == isNormLayer)
                    return;

                isNormLayer = value;
                OnPropertyChanged(nameof(IsNormLayer));
            }
        }
        public bool HasBias
        {
            get { return hasBias; }
            set
            {
                if (value == hasBias)
                    return;

                hasBias = value;
                OnPropertyChanged(nameof(HasBias));
            }
        }
        public bool MirrorPad
        {
            get { return mirrorPad; }
            set
            {
                if (value == mirrorPad)
                    return;

                mirrorPad = value;
                OnPropertyChanged(nameof(MirrorPad));
            }
        }
        public bool RandomCrop
        {
            get { return randomCrop; }
            set
            {
                if (value == randomCrop)
                    return;

                randomCrop = value;
                OnPropertyChanged(nameof(RandomCrop));
            }
        }
        public bool Scaling
        {
            get { return scaling; }
            set
            {
                if (value == scaling)
                    return;

                scaling = value;
                OnPropertyChanged(nameof(Scaling));
            }
        }
        public bool AcrossChannels
        {
            get { return acrossChannels; }
            set
            {
                if (value == acrossChannels)
                    return;

                acrossChannels = value;
                OnPropertyChanged(nameof(AcrossChannels));
            }
        }
        public int WeightsSnapshotX
        {
            get { return weightsSnapshotX; }
            set
            {
                if (value == weightsSnapshotX)
                    return;

                weightsSnapshotX = value;
                OnPropertyChanged(nameof(WeightsSnapshotX));
            }
        }
        public int WeightsSnapshotY
        {
            get { return weightsSnapshotY; }
            set
            {
                if (value == weightsSnapshotY)
                    return;

                weightsSnapshotY = value;
                OnPropertyChanged(nameof(WeightsSnapshotY));
            }
        }
        public UInt64 InputCount
        {
            get { return inputCount; }
            set
            {
                if (value == inputCount)
                    return;

                inputCount = value;
                OnPropertyChanged(nameof(InputCount));
            }
        }
        public UInt64 LayerIndex
        {
            get { return layerIndex; }
            set
            {
                if (value == layerIndex)
                    return;

                layerIndex = value;
                OnPropertyChanged(nameof(LayerIndex));
            }
        }
        public UInt64 NeuronCount
        {
            get { return neuronCount; }
            set
            {
                if (value == neuronCount)
                    return;

                neuronCount = value;
                OnPropertyChanged(nameof(NeuronCount));
            }
        }
        public UInt64 C
        {
            get { return c; }
            set
            {
                if (value == c)
                    return;

                c = value;
                OnPropertyChanged(nameof(C));
            }
        }
        public UInt64 D
        {
            get { return d; }
            set
            {
                if (value == d)
                    return;

                d = value;
                OnPropertyChanged(nameof(D));
            }
        }
        public UInt64 H
        {
            get { return h; }
            set
            {
                if (value == h)
                    return;

                h = value;
                OnPropertyChanged(nameof(H));
            }
        }
        public UInt64 W
        {
            get { return w; }
            set
            {
                if (value == w)
                    return;

                w = value;
                OnPropertyChanged(nameof(W));
            }
        }
        public UInt64 KernelW
        {
            get { return kernelW; }
            set
            {
                if (value == kernelW)
                    return;

                kernelW = value;
                OnPropertyChanged(nameof(KernelW));
            }
        }
        public UInt64 KernelH
        {
            get { return kernelH; }
            set
            {
                if (value == kernelH)
                    return;

                kernelH = value;
                OnPropertyChanged(nameof(KernelH));
            }
        }
        public UInt64 DilationW
        {
            get { return dilationW; }
            set
            {
                if (value == dilationW)
                    return;

                dilationW = value;
                OnPropertyChanged(nameof(DilationW));
            }
        }
        public UInt64 DilationH
        {
            get { return dilationH; }
            set
            {
                if (value == dilationH)
                    return;

                dilationH = value;
                OnPropertyChanged(nameof(DilationH));
            }
        }
        public UInt64 StrideW
        {
            get { return strideW; }
            set
            {
                if (value == strideW)
                    return;

                strideW = value;
                OnPropertyChanged(nameof(StrideW));
            }
        }
        public UInt64 StrideH
        {
            get { return strideH; }
            set
            {
                if (value == strideH)
                    return;

                strideH = value;
                OnPropertyChanged(nameof(StrideH));
            }
        }
        public UInt64 PadD
        {
            get { return padD; }
            set
            {
                if (value == padD)
                    return;

                padD = value;
                OnPropertyChanged(nameof(PadD));
            }
        }
        public UInt64 PadH
        {
            get { return padH; }
            set
            {
                if (value == padH)
                    return;

                padH = value;
                OnPropertyChanged(nameof(PadH));
            }
        }
        public UInt64 PadW
        {
            get { return padW; }
            set
            {
                if (value == padW)
                    return;

                padW = value;
                OnPropertyChanged(nameof(PadW));
            }
        }
        public UInt64 Multiplier
        {
            get { return multiplier; }
            set
            {
                if (value == multiplier)
                    return;

                multiplier = value;
                OnPropertyChanged(nameof(Multiplier));
            }
        }
        public UInt64 Groups
        {
            get { return groups; }
            set
            {
                if (value == groups)
                    return;

                groups = value;
                OnPropertyChanged(nameof(Groups));
            }
        }
        public UInt64 Group
        {
            get { return group; }
            set
            {
                if (value == group)
                    return;

                group = value;
                OnPropertyChanged(nameof(Group));
            }
        }
        public UInt64 LocalSize
        {
            get { return localSize; }
            set
            {
                if (value == localSize)
                    return;

                localSize = value;
                OnPropertyChanged(nameof(LocalSize));
            }
        }
        public UInt64 WeightCount
        {
            get { return weightCount; }
            set
            {
                if (value == weightCount)
                    return;

                weightCount = value;
                OnPropertyChanged(nameof(WeightCount));
            }
        }

        public bool HasWeights { get { return WeightCount > 0; } }
        
        public UInt64 BiasCount
        {
            get { return biasCount; }
            set
            {
                if (value == biasCount)
                    return;

                biasCount = value;
                OnPropertyChanged(nameof(BiasCount));
            }
        }
        public UInt64 GroupSize
        {
            get { return groupSize; }
            set
            {
                if (value == groupSize)
                    return;

                groupSize = value;
                OnPropertyChanged(nameof(GroupSize));
            }
        }
        public UInt64 InputC
        {
            get { return inputC; }
            set
            {
                if (value == inputC)
                    return;

                inputC = value;
                OnPropertyChanged(nameof(InputC));
            }
        }
        public UInt64 GroupIndex
        {
            get { return groupIndex; }
            set
            {
                if (value == groupIndex)
                    return;

                groupIndex = value;
                OnPropertyChanged(nameof(GroupIndex));
            }
        }
        public UInt64 LabelIndex
        {
            get { return labelIndex; }
            set
            {
                if (value == labelIndex)
                    return;

                labelIndex = value;
                OnPropertyChanged(nameof(LabelIndex));
            }
        }
        public Float Dropout
        {
            get { return dropout; }
            set
            {
                if (value == dropout)
                    return;

                dropout = value;
                OnPropertyChanged(nameof(Dropout));
            }
        }
        public Float Cutout
        {
            get { return cutout; }
            set
            {
                if (value == cutout)
                    return;

                cutout = value;
                OnPropertyChanged(nameof(Cutout));
            }
        }
        public DNNStats NeuronsStats
        {
            get { return neuronsStats; }
            set
            {
                if (value == neuronsStats)
                    return;

                neuronsStats = value;
                OnPropertyChanged(nameof(NeuronsStats));
            }
        }
        public DNNStats WeightsStats
        {
            get { return weightsStats; }
            set
            {
                if (value == weightsStats)
                    return;

                weightsStats = value;
                OnPropertyChanged(nameof(WeightsStats));
            }
        }
        public DNNStats BiasesStats
        {
            get { return biasesStats; }
            set
            {
                if (value == biasesStats)
                    return;

                biasesStats = value;
                OnPropertyChanged(nameof(BiasesStats));
            }
        }
        public Float Weight
        {
            get { return weight; }
            set
            {
                if (value == weight)
                    return;

                weight = value;
                OnPropertyChanged(nameof(Weight));
            }
        }
        public Float Alpha
        {
            get { return alpha; }
            set
            {
                if (value == alpha)
                    return;

                alpha = value;
                OnPropertyChanged(nameof(Alpha));
            }
        }
        public Float Beta
        {
            get { return beta; }
            set
            {
                if (value == beta)
                    return;

                beta = value;
                OnPropertyChanged(nameof(Beta));
            }
        }
        public Float K
        {
            get { return k; }
            set
            {
                if (value == k)
                    return;

                k = value;
                OnPropertyChanged(nameof(K));
            }
        }
        public Float P
        {
            get { return p; }
            set
            {
                if (value == p)
                    return;

                p = value;
                OnPropertyChanged(nameof(P));
            }
        }
        public Float Momentum
        {
            get { return momentum; }
            set
            {
                if (value == momentum)
                    return;

                momentum = value;
                OnPropertyChanged(nameof(Momentum));
            }
        }
        public Float Eps
        {
            get { return eps; }
            set
            {
                if (value == eps)
                    return;

                eps = value;
                OnPropertyChanged(nameof(Eps));
            }
        }
        public DNNReduceOperations ReduceOperation
        {
            get { return reduceOperation; }
            set
            {
                if (value == reduceOperation)
                    return;

                reduceOperation = value;
                OnPropertyChanged(nameof(ReduceOperation));
            }
        }
        public DNNAlgorithms Algorithm
        {
            get { return algorithm; }
            set
            {
                if (value == algorithm)
                    return;

                algorithm = value;
                OnPropertyChanged(nameof(Algorithm));
            }
        }
        public Float FactorH
        {
            get { return factorH; }
            set
            {
                if (value == factorH)
                    return;

                factorH = value;
                OnPropertyChanged(nameof(FactorH));
            }
        }
        public Float FactorW
        {
            get { return factorW; }
            set
            {
                if (value == factorW)
                    return;

                factorW = value;
                OnPropertyChanged(nameof(FactorW));
            }
        }
        public Float FPropLayerTime
        {
            get { return fPropLayerTime; }
            set
            {
                if (value == fPropLayerTime)
                    return;

                fPropLayerTime = value;
                OnPropertyChanged(nameof(FPropLayerTime));
            }
        }
        public Float BPropLayerTime
        {
            get { return bPropLayerTime; }
            set
            {
                if (value == bPropLayerTime)
                    return;

                bPropLayerTime = value;
                OnPropertyChanged(nameof(BPropLayerTime));
            }
        }
        public Float UpdateLayerTime
        {
            get { return updateLayerTime; }
            set
            {
                if (value == updateLayerTime)
                    return;

                updateLayerTime = value;
                OnPropertyChanged(nameof(UpdateLayerTime));
            }
        }

        public DNNLayerInfo()
        {
            name = string.Empty;
            description = string.Empty;
            inputs = new System.Collections.Generic.List<UInt64>();
            inputsNames = new System.Collections.Generic.List<string>();
            weightsSnapshotX = 0;
            weightsSnapshotY = 0;
            weightsSnapshot = new WriteableBitmap(new PixelSize(1, 1), new Vector(96, 96));
            neuronsStats = new DNNStats((Float)0, (Float)0, (Float)0, (Float)0);
            weightsStats = new DNNStats((Float)0, (Float)0, (Float)0, (Float)0);
            biasesStats = new DNNStats((Float)0, (Float)0, (Float)0, (Float)0);
        }

        protected virtual void OnPropertyChanged([CallerMemberName] string? propertyName = null)
        {
            PropertyChanged?.Invoke(this, new PropertyChangedEventArgs(propertyName));
        }
    }

    public class DNNModel : IDisposable
    {
        private const string library = "dnn";
        private const CharSet charSet = CharSet.Ansi;
        private const UnmanagedType stringType = UnmanagedType.LPStr;
        private const CallingConvention CC = CallingConvention.Cdecl;

        [DllImport(library, BestFitMapping = true, CallingConvention = CC, CharSet = charSet, ExactSpelling = true)]
        private static extern void DNNDataprovider([MarshalAs(stringType)] string directory);

        [DllImport(library, BestFitMapping = true, CallingConvention = CC, CharSet = charSet, ExactSpelling = true)]
        private static extern int DNNRead([MarshalAs(stringType)] string definition, [In, Out] ref CheckMsg checkMsg);
        [DllImport(library, BestFitMapping = true, CallingConvention = CC, CharSet = charSet, ExactSpelling = true)]
        [return: MarshalAs(UnmanagedType.U1)]
        private static extern bool DNNLoadDataset();
        [DllImport(library, BestFitMapping = true, CallingConvention = CC, CharSet = charSet, ExactSpelling = true)]
        private static extern void DNNGetTrainingInfo([In, Out] ref TrainingInfo info);
        [DllImport(library, BestFitMapping = true, CallingConvention = CC, CharSet = charSet, ExactSpelling = true)]
        private static extern void DNNGetTestingInfo([In, Out] ref TestingInfo info);
        [DllImport(library, BestFitMapping = true, CallingConvention = CC, CharSet = charSet, ExactSpelling = true)]
        private static extern void DNNGetModelInfo([In, Out] ref ModelInfo info);
        [DllImport(library, BestFitMapping = true, CallingConvention = CC, CharSet = charSet, ExactSpelling = true)]
        private static extern void DNNGetLayerInfo(UInt64 layerIndex, [In, Out] ref LayerInfo info);
        [DllImport(library, BestFitMapping = true, CallingConvention = CC, CharSet = charSet, ExactSpelling = true)]
        private static extern void DNNGetLayerInputs(UInt64 layerIndex, [MarshalAs(UnmanagedType.LPArray, ArraySubType = UnmanagedType.U8, SizeConst = 10)][In,Out] UInt64[] inputs);
        [DllImport(library, BestFitMapping = true, CallingConvention = CC, CharSet = charSet, ExactSpelling = true)]
        private static extern Optimizers GetOptimizer();
        [DllImport(library, BestFitMapping = true, CallingConvention = CC, CharSet = charSet, ExactSpelling = true)]
        private static extern void DNNModelDispose();
        [DllImport(library, BestFitMapping = true, CallingConvention = CC, CharSet = charSet, ExactSpelling = true)]
        private static extern void DNNDataproviderDispose();
        [DllImport(library, BestFitMapping = true, CallingConvention = CC, CharSet = charSet, ExactSpelling = true)]
        private static extern void DNNPersistOptimizer([MarshalAs(UnmanagedType.U1)] bool persistOptimizer);
        [DllImport(library, BestFitMapping = true, CallingConvention = CC, CharSet = charSet, ExactSpelling = true)]
        private static extern void DNNDisableLocking([MarshalAs(UnmanagedType.U1)] bool disable);
        [DllImport(library, BestFitMapping = true, CallingConvention = CC, CharSet = charSet, ExactSpelling = true)]
        [return: MarshalAs(UnmanagedType.U1)]
        private static extern bool DNNSetShuffleCount(UInt64 count);
        [DllImport(library, BestFitMapping = true, CallingConvention = CC, CharSet = charSet, ExactSpelling = true)]
        [return: MarshalAs(UnmanagedType.U1)]
        private static extern bool DNNBatchNormUsed();
        [DllImport(library, BestFitMapping = true, CallingConvention = CC, CharSet = charSet, ExactSpelling = true)]
        [return: MarshalAs(UnmanagedType.U1)]
        private static extern bool DNNStochasticEnabled();
        [DllImport(library, BestFitMapping = true, CallingConvention = CC, CharSet = charSet, ExactSpelling = true)]
        private static extern void DNNRefreshStatistics(UInt64 layerIndex, [In,Out] ref StatsInfo info);
        [DllImport(library, BestFitMapping = true, CallingConvention = CC, CharSet = charSet, ExactSpelling = true)]
        [return: MarshalAs(UnmanagedType.U1)]
        private static extern bool DNNGetInputSnapShot([MarshalAs(UnmanagedType.LPArray, ArraySubType = UnmanagedType.R4, SizeConst = 10000000)][In,Out] Float[] snapshot, [MarshalAs(UnmanagedType.LPArray, ArraySubType = UnmanagedType.U8, SizeConst = 10)][In,Out] UInt64[] label);
        [DllImport(library, BestFitMapping = true, CallingConvention = CC, CharSet = charSet, ExactSpelling = true)]
        private static extern void DNNGetImage(UInt64 layerIndex, Byte fillColor, [MarshalAs(UnmanagedType.LPArray, ArraySubType = UnmanagedType.U1, SizeConst = 500000000)][In,Out] Byte[] image);
        [DllImport(library, BestFitMapping = true, CallingConvention = CC, CharSet = charSet, ExactSpelling = true)]
        [return: MarshalAs(UnmanagedType.U1)]
        private static extern bool DNNSetFormat([MarshalAs(UnmanagedType.U1)] bool plain);
        [DllImport(library, BestFitMapping = true, CallingConvention = CC, CharSet = charSet, ExactSpelling = true)]
        private static extern void DNNSetOptimizer(Optimizers optimizer);
        [DllImport(library, BestFitMapping = true, CallingConvention = CC, CharSet = charSet, ExactSpelling = true)]
        private static extern void DNNResetOptimizer();
        [DllImport(library, BestFitMapping = true, CallingConvention = CC, CharSet = charSet, ExactSpelling = true)]
        private static extern void DNNSetUseTrainingStrategy([MarshalAs(UnmanagedType.U1)] bool enable);
        [DllImport(library, BestFitMapping = true, CallingConvention = CC, CharSet = charSet, ExactSpelling = true)]
        private static extern void DNNSetCostIndex(UInt64 costLayerIndex);
        [DllImport(library, BestFitMapping = true, CallingConvention = CC, CharSet = charSet, ExactSpelling = true)]
        private static extern void DNNGetCostInfo(UInt64 index, [In, Out] ref CostInfo info);
        [DllImport(library, BestFitMapping = true, CallingConvention = CC, CharSet = charSet, ExactSpelling = true)]
        private static extern void DNNAddTrainingRate(ref TrainingRate rate, [MarshalAs(UnmanagedType.U1)] bool clear, UInt64 gotoEpoch, UInt64 trainSamples);
        [DllImport(library, BestFitMapping = true, CallingConvention = CC, CharSet = charSet, ExactSpelling = true)]
        private static extern void DNNAddTrainingRateSGDR(ref TrainingRate rate, [MarshalAs(UnmanagedType.U1)] bool clear, UInt64 gotoEpoch, UInt64 gotoCycle, UInt64 trainSamples);
        [DllImport(library, BestFitMapping = true, CallingConvention = CC, CharSet = charSet, ExactSpelling = true)]
        private static extern void DNNClearTrainingStrategies();
        [DllImport(library, BestFitMapping = true, CallingConvention = CC, CharSet = charSet, ExactSpelling = true)]
        private static extern void DNNAddTrainingStrategy(ref TrainingStrategy strategy);
        [DllImport(library, BestFitMapping = true, CallingConvention = CC, CharSet = charSet, ExactSpelling = true)]
        unsafe private static extern void DNNSetNewEpochDelegate(void* newEpoch);
        [DllImport(library, BestFitMapping = true, CallingConvention = CC, CharSet = charSet, ExactSpelling = true)]
        private static extern void DNNTraining();
        [DllImport(library, BestFitMapping = true, CallingConvention = CC, CharSet = charSet, ExactSpelling = true)]
        private static extern void DNNTesting();
        [DllImport(library, BestFitMapping = true, CallingConvention = CC, CharSet = charSet, ExactSpelling = true)]
        private static extern void DNNStop();
        [DllImport(library, BestFitMapping = true, CallingConvention = CC, CharSet = charSet, ExactSpelling = true)]
        private static extern void DNNPause();
        [DllImport(library, BestFitMapping = true, CallingConvention = CC, CharSet = charSet, ExactSpelling = true)]
        private static extern void DNNResume();
        [DllImport(library, BestFitMapping = true, CallingConvention = CC, CharSet = charSet, ExactSpelling = true)]
        private static extern void DNNSetLocked([MarshalAs(UnmanagedType.U1)] bool locked);
        [DllImport(library, BestFitMapping = true, CallingConvention = CC, CharSet = charSet, ExactSpelling = true)]
        private static extern void DNNSetLayerLocked(UInt64 layerIndex, [MarshalAs(UnmanagedType.U1)] bool locked);
        [DllImport(library, BestFitMapping = true, CallingConvention = CC, CharSet = charSet, ExactSpelling = true)]
        [return: MarshalAs(UnmanagedType.U1)]
        private static extern bool DNNCheck([MarshalAs(stringType)][In, Out] StringBuilder definition, [In, Out] ref CheckMsg checkMsg);
        [DllImport(library, BestFitMapping = true, CallingConvention = CC, CharSet = charSet, ExactSpelling = true)]
        private static extern int DNNLoad([MarshalAs(stringType)] string fileName, [In, Out] ref CheckMsg checkMsg);
        [DllImport(library, BestFitMapping = true, CallingConvention = CC, CharSet = charSet, ExactSpelling = true)]
        private static extern void DNNResetWeights();
        [DllImport(library, BestFitMapping = true, CallingConvention = CC, CharSet = charSet, ExactSpelling = true)]
        [return: MarshalAs(UnmanagedType.U1)]
        private static extern bool DNNLoadModel([MarshalAs(stringType)] string fileName);
        [DllImport(library, BestFitMapping = true, CallingConvention = CC, CharSet = charSet, ExactSpelling = true)]
        [return: MarshalAs(UnmanagedType.U1)]
        private static extern bool DNNSaveModel([MarshalAs(stringType)] string fileName);
        [DllImport(library, BestFitMapping = true, CallingConvention = CC, CharSet = charSet, ExactSpelling = true)]
        [return: MarshalAs(UnmanagedType.U1)]
        private static extern bool DNNClearLog();
        [DllImport(library, BestFitMapping = true, CallingConvention = CC, CharSet = charSet, ExactSpelling = true)]
        [return: MarshalAs(UnmanagedType.U1)]
        private static extern bool DNNLoadLog([MarshalAs(stringType)] string fileName);
        [DllImport(library, BestFitMapping = true, CallingConvention = CC, CharSet = charSet, ExactSpelling = true)]
        [return: MarshalAs(UnmanagedType.U1)]
        private static extern bool DNNSaveLog([MarshalAs(stringType)] string fileName);
        [DllImport(library, BestFitMapping = true, CallingConvention = CC, CharSet = charSet, ExactSpelling = true)]
        private static extern int DNNLoadWeights([MarshalAs(stringType)] string fileName, [MarshalAs(UnmanagedType.U1)] bool persistOptimizer, [MarshalAs(UnmanagedType.U1)] bool skipCheck);
        [DllImport(library, BestFitMapping = true, CallingConvention = CC, CharSet = charSet, ExactSpelling = true)]
        private static extern int DNNSaveWeights([MarshalAs(stringType)] string fileName, [MarshalAs(UnmanagedType.U1)] bool persistOptimizer);
        [DllImport(library, BestFitMapping = true, CallingConvention = CC, CharSet = charSet, ExactSpelling = true)]
        private static extern int DNNLoadLayerWeights([MarshalAs(stringType)] string fileName, UInt64 layerIndex, [MarshalAs(UnmanagedType.U1)] bool persistOptimizer);
        [DllImport(library, BestFitMapping = true, CallingConvention = CC, CharSet = charSet, ExactSpelling = true)]
        private static extern int DNNSaveLayerWeights([MarshalAs(stringType)] string fileName, UInt64 layerIndex, [MarshalAs(UnmanagedType.U1)] bool persistOptimizer);
        [DllImport(library, BestFitMapping = true, CallingConvention = CC, CharSet = charSet, ExactSpelling = true)]
        private static extern void DNNResetLayerWeights(UInt64 layerIndex);
        [DllImport(library, BestFitMapping = true, CallingConvention = CC, CharSet = charSet, ExactSpelling = true)]
        private static extern void DNNGetConfusionMatrix(UInt64 costLayerIndex, [MarshalAs(UnmanagedType.LPArray, ArraySubType = UnmanagedType.U8, SizeConst = 10000000)][In, Out] UInt64[] confusionMatrix);
        [DllImport(library, BestFitMapping = true, CallingConvention = CC, CharSet = charSet, ExactSpelling = true)]
        private static extern void DNNGetLayerWeights(UInt64 layerIndex, [MarshalAs(UnmanagedType.LPArray, ArraySubType = UnmanagedType.R4, SizeConst = 500000000)] [In,Out] Float[] weights, [MarshalAs(UnmanagedType.LPArray, ArraySubType = UnmanagedType.R4, SizeConst = 5000000)][In, Out] Float[] biases);

        private static Byte FloatSaturate(Float value) => value > (Float)255 ? (Byte)255 : value < (Float)0 ? (Byte)0 : (Byte)value;
        private static readonly bool IsWindows = RuntimeInformation.IsOSPlatform(OSPlatform.Windows);

        public delegate void TrainProgressEventDelegate(DNNOptimizers Optim, UInt64 BatchSize, UInt64 Cycle, UInt64 TotalCycles, UInt64 Epoch, UInt64 TotalEpochs, bool HorizontalFlip, bool VerticalFlip, Float InputDropout, Float Cutout, bool CutMix, Float AutoAugment, Float ColorCast, UInt64 ColorAngle, Float Distortion, DNNInterpolations Interpolation, Float Scaling, Float Rotation, UInt64 SampleIndex, Float Rate, Float Momentum, Float Beta2, Float Gamma, Float L2Penalty, Float Dropout, Float AvgTrainLoss, Float TrainErrorPercentage, Float TrainAccuracy, UInt64 TrainErrors, Float AvgTestLoss, Float TestErrorPercentage, Float TestAccuracy, UInt64 TestErrors, DNNStates State, DNNTaskStates TaskState);
        public delegate void TestProgressEventDelegate(UInt64 BatchSize, UInt64 SampleIndex, Float AvgTestLoss, Float TestErrorPercentage, Float TestAccuracy, UInt64 TestErrors, DNNStates State, DNNTaskStates TaskState);
        [UnmanagedFunctionPointer(CallingConvention.Cdecl, CharSet = CharSet.Ansi)]
        public delegate void NewEpochEventDelegate(UInt64 Cycle, UInt64 Epoch, UInt64 TotalEpochs, UInt64 Optimizer, Float Beta2, Float Gamma, Float Eps, [MarshalAs(UnmanagedType.U1)] bool HorizontalFlip, [MarshalAs(UnmanagedType.U1)] bool VerticalFlip, Float InputDropout, Float Cutout, [MarshalAs(UnmanagedType.U1)] bool CutMix, Float AutoAugment, Float ColorCast, UInt64 ColorAngle, Float Distortion, UInt64 Interpolation, Float Scaling, Float Rotation, Float Rate, UInt64 N, UInt64 D, UInt64 H, UInt64 W, UInt64 PadD, UInt64 PadH, UInt64 PadW, Float Momentum, Float L2Penalty, Float Dropout, Float AvgTrainLoss, Float TrainErrorPercentage, Float TrainAccuracy, UInt64 TrainErrors, Float AvgTestLoss, Float TestErrorPercentage, Float TestAccuracy, UInt64 TestErrors, UInt64 ElapsedNanoSecondes);
        
		private readonly System.Timers.Timer WorkerTimer;
		private readonly StringBuilder sb;
		// private string oldWeightSaveFileName;

        public TrainProgressEventDelegate? TrainProgress = null;
        public TestProgressEventDelegate? TestProgress = null;
		public NewEpochEventDelegate? NewEpoch = null;

		public Byte BackgroundColor;
		public int SelectedIndex;
        public System.Collections.ObjectModel.ObservableCollection<DNNLayerInfo>? Layers = null;
        public Avalonia.Media.Imaging.WriteableBitmap? InputSnapshot = null;
        public string Label = string.Empty;
		public DNNCostLayer[]? CostLayers = null;
        public Float[] MeanTrainSet;
        public Float[] StdTrainSet;
        public UInt64[]? ConfusionMatrix;
        public string[][]? LabelsCollection = null;
        public bool UseTrainingStrategy;
        public System.Collections.ObjectModel.ObservableCollection<DNNTrainingStrategy>? TrainingStrategies = null;
        public DNNTrainingRate[]? TrainingRates = null;
        public DNNTrainingRate? TrainingRate = null;
		public string Definition;
		public string StorageDirectory;
		public string DatasetsDirectory;
		public string DefinitionsDirectory;
		public string Name = string.Empty;
		public string DurationString = string.Empty;
		public DNNDatasets Dataset;
		public DNNOptimizers Optimizer;
		public DNNCosts CostFunction;
		public Stopwatch Duration;
		public bool HorizontalFlip;
        public bool VerticalFlip;
        public bool MeanStdNormalization;
        public bool IsTraining;
        public UInt64 CostIndex;
		public UInt64 Hierarchies;
		public UInt64 ClassCount;
		public UInt64 GroupIndex;
		public UInt64 LabelIndex;
		public UInt64 BatchSize;
		public UInt64 Height;
		public UInt64 Width;
		public UInt64 PadH;
		public UInt64 PadW;
		public UInt64 LayerCount;
		public UInt64 Multiplier;
		public UInt64 CostLayerCount;
		public UInt64 TrainingSamples;
		public UInt64 AdjustedTrainSamplesCount;
		public UInt64 TestingSamples;
		public UInt64 AdjustedTestSamplesCount;
		public UInt64 Cycle;
		public UInt64 TotalCycles;
		public UInt64 Epoch;
		public UInt64 TotalEpochs;
		public Float Gamma;
		public Float ColorCast;
		public UInt64 ColorAngle;
		public DNNInterpolations Interpolation;
		public UInt64 SampleIndex;
		public UInt64 TrainErrors;
		public UInt64 TestErrors;
		public UInt64 BlockSize;
		public Float InputDropout;
		public Float Cutout;
		public bool CutMix;
        public Float AutoAugment;
		public Float Distortion;
		public Float Scaling;
		public Float Rotation;
		public Float AvgTrainLoss;
		public Float TrainErrorPercentage;
		public Float AvgTestLoss;
		public Float TestErrorPercentage;
		public Float Rate;
		public Float Momentum;
		public Float Beta2;
		public Float L2Penalty;
		public Float Dropout;
		public Float SampleRate;
		public DNNStates State;
		public DNNStates OldState;
		public DNNTaskStates TaskState;
		public Float fpropTime;
		public Float bpropTime;
		public Float updateTime;
		public bool PersistOptimizer;
        public bool DisableLocking;
        public bool PlainFormat;
        private bool disposedValue = false;

        private int elapsedInProgress;

        public void OnElapsed(object? sender, System.Timers.ElapsedEventArgs e)
        {
            // The timer fires on thread pool threads and can overlap with a previous
            // tick that is still blocked in native code; serialize ticks to avoid
            // reentrant native calls and races on the shared StringBuilder.
            if (System.Threading.Interlocked.Exchange(ref elapsedInProgress, 1) != 0)
                return;

            try
            {
                OnElapsedCore();
            }
            finally
            {
                System.Threading.Interlocked.Exchange(ref elapsedInProgress, 0);
            }
        }

        private void OnElapsedCore()
        {
            sb.Length = 0;
            if (Duration.Elapsed.Days > 0)
            {
                if (Duration.Elapsed.Days == 1)
                    sb.AppendFormat("{0:D} day {1:D2}:{2:D2}:{3:D2}", Duration.Elapsed.Days, Duration.Elapsed.Hours, Duration.Elapsed.Minutes, Duration.Elapsed.Seconds);
                else
                    sb.AppendFormat("{0:D} days {1:D2}:{2:D2}:{3:D2}", Duration.Elapsed.Days, Duration.Elapsed.Hours, Duration.Elapsed.Minutes, Duration.Elapsed.Seconds);
            }
            else
                sb.AppendFormat("{0:D2}:{1:D2}:{2:D2}", Duration.Elapsed.Hours, Duration.Elapsed.Minutes, Duration.Elapsed.Seconds);
            DurationString = sb.ToString();

            if (IsTraining)
            {
                var info = new TrainingInfo();
                DNNGetTrainingInfo(ref info);

                TotalCycles = info.TotalCycles;
                TotalEpochs = info.TotalEpochs;
                Cycle = info.Cycle;
                Epoch = info.Epoch;
                SampleIndex = info.SampleIndex;

                Rate = info.Rate;
                if (Optimizer != (DNNOptimizers)info.Optimizer)
                    Optimizer = (DNNOptimizers)info.Optimizer;

                Momentum = info.Momentum;
                Beta2 = info.Beta2;
                L2Penalty = info.L2Penalty;
                Gamma = info.Gamma;
                Dropout = info.Dropout;
                BatchSize = info.BatchSize;
                Height = info.Height;
                Width = info.Width;
                PadH = info.PadH;
                PadW = info.PadW;

                HorizontalFlip = info.HorizontalFlip;
                VerticalFlip = info.VerticalFlip;
                InputDropout = info.InputDropout;
                Cutout = info.Cutout;
                CutMix = info.CutMix;
                AutoAugment = info.AutoAugment;
                ColorCast = info.ColorCast;
                ColorAngle = info.ColorAngle;
                Distortion = info.Distortion;
                Interpolation = (DNNInterpolations)info.Interpolation;
                Scaling = info.Scaling;
                Rotation = info.Rotation;

                AvgTrainLoss = info.AvgTrainLoss;
                TrainErrorPercentage = info.TrainErrorPercentage;
                TrainErrors = info.TrainErrors;
                AvgTestLoss = info.AvgTestLoss;
                TestErrorPercentage = info.TestErrorPercentage;
                TestErrors = info.TestErrors;

                SampleRate = info.SampleSpeed;

                State = (DNNStates)info.State;
                TaskState = (DNNTaskStates)info.TaskState;

                if (BatchSize > 0)
                {
                    AdjustedTrainSamplesCount = TrainingSamples % BatchSize == 0 ? TrainingSamples : ((TrainingSamples / BatchSize) + 1) * BatchSize;
                    AdjustedTestSamplesCount = TestingSamples % BatchSize == 0 ? TestingSamples : ((TestingSamples / BatchSize) + 1) * BatchSize;
                }

                if (TrainProgress != null)
                    TrainProgress(Optimizer, BatchSize, Cycle, TotalCycles, Epoch, TotalEpochs, HorizontalFlip, VerticalFlip, InputDropout, Cutout, CutMix, AutoAugment, ColorCast, ColorAngle, Distortion, Interpolation, Scaling, Rotation, SampleIndex, Rate, Momentum, Beta2, Gamma, L2Penalty, Dropout, AvgTrainLoss, TrainErrorPercentage, (Float)100 - TrainErrorPercentage, TrainErrors, AvgTestLoss, TestErrorPercentage, (Float)100 - TestErrorPercentage, TestErrors, State, TaskState);

                if (State != OldState)
                {
                    OldState = State;
                    SampleRate = (Float)0;
                }
            }
            else
            {
                var info = new TestingInfo();
                DNNGetTestingInfo(ref info);

                SampleIndex = info.SampleIndex;
                BatchSize = info.BatchSize;
                Height = info.Height;
                Width = info.Width;
                PadH = info.PadH;
                PadW = info.PadW;
                AvgTestLoss = info.AvgTestLoss;
                TestErrorPercentage = info.TestErrorPercentage;
                TestErrors = info.TestErrors;
                State = (DNNStates)(info.State);
                TaskState = (DNNTaskStates)info.TaskState;
                SampleRate = info.SampleSpeed;

                if (BatchSize > 0)
                    AdjustedTestSamplesCount = TestingSamples % BatchSize == 0 ? TestingSamples : ((TestingSamples / BatchSize) + 1) * BatchSize;

                if (TestProgress != null)
                    TestProgress(BatchSize, SampleIndex, AvgTestLoss, TestErrorPercentage, (Float)100 - TestErrorPercentage, TestErrors, State, TaskState);

                if (State != OldState)
                {
                    OldState = State;
                    SampleRate = (Float)0;
                }
            }
        }

        static public string[] GetTextLabels(string fileName)
        {	         
            int lines = 0;
            string[] list = new string[1];

            try
            {
                using (var streamReader = File.OpenText(fileName))
                {
                    var str = streamReader.ReadLine();
                    while (str != null)
                    {
                        lines++;
                        str = streamReader.ReadLine();
                    }
                }

                list = new string[lines];
                lines = 0;

                using (var streamReader = File.OpenText(fileName))
                {
                    var str = streamReader.ReadLine();
                    while (str != null)
                    {
                        list[lines++] = new string(str);
                        str = streamReader.ReadLine();
                    }
                }
            }
            catch (IOException)
            {
            }
		
            return list;
        }

        static public ref DNNLayerInfo? GetLayerInfo(ref DNNLayerInfo? infoManaged, UInt64 layerIndex)
        {
            if (infoManaged == null)
                infoManaged = new DNNLayerInfo();

            var infoNative = new LayerInfo();
            DNNGetLayerInfo(layerIndex, ref infoNative);

            infoManaged.Name = (string)infoNative.Name;
            infoManaged.Description = (string)infoNative.Description;

            infoManaged.LayerType = (DNNLayerTypes)infoNative.LayerType;
            infoManaged.IsNormLayer =
                infoManaged.LayerType == DNNLayerTypes.BatchNorm ||
                infoManaged.LayerType == DNNLayerTypes.BatchNormActivation ||
                infoManaged.LayerType == DNNLayerTypes.BatchNormActivationDropout ||
                infoManaged.LayerType == DNNLayerTypes.BatchNormRelu ||
                infoManaged.LayerType == DNNLayerTypes.GroupNorm ||
                infoManaged.LayerType == DNNLayerTypes.LayerNorm;

            infoManaged.Activation = infoManaged.LayerType == DNNLayerTypes.BatchNormRelu
                ? DNNActivations.Relu
                : (DNNActivations)infoNative.Activation;
            infoManaged.Algorithm = (DNNAlgorithms)infoNative.Algorithm;
            infoManaged.ReduceOperation = (DNNReduceOperations)infoNative.ReduceOperation;
            infoManaged.Cost = (DNNCosts)infoNative.Cost;
            infoManaged.NeuronCount = infoNative.NeuronCount;
            infoManaged.WeightCount = infoNative.WeightCount;
            infoManaged.BiasCount = infoNative.BiasesCount;
            infoManaged.LayerIndex = layerIndex; // infoNative.LayerIndex;
            infoManaged.InputCount = infoNative.InputsCount;
            UInt64[] inputs = new UInt64[infoNative.InputsCount];
            DNNGetLayerInputs(layerIndex, inputs);
            infoManaged.Inputs = [.. inputs];
            infoManaged.C = infoNative.C;
            infoManaged.D = infoNative.D;
            infoManaged.H = infoNative.H;
            infoManaged.W = infoNative.W;
            infoManaged.PadD = infoNative.PadD;
            infoManaged.PadH = infoNative.PadH;
            infoManaged.PadW = infoNative.PadW;
            infoManaged.KernelH = infoNative.KernelH;
            infoManaged.KernelW = infoNative.KernelW;
            infoManaged.StrideH = infoNative.StrideH;
            infoManaged.StrideW = infoNative.StrideW;
            infoManaged.DilationH = infoNative.DilationH;
            infoManaged.DilationW = infoNative.DilationW;
            infoManaged.Multiplier = infoNative.Multiplier;
            infoManaged.Groups = infoNative.Groups;
            infoManaged.Group = infoNative.Group;
            infoManaged.LocalSize = infoNative.LocalSize;
            infoManaged.Dropout = infoNative.Dropout;
            infoManaged.Weight = infoNative.Weight;
            infoManaged.GroupIndex = infoNative.GroupIndex;
            infoManaged.LabelIndex = infoNative.LabelIndex;
            infoManaged.InputC = infoNative.InputC;
            infoManaged.Alpha = infoNative.Alpha;
            infoManaged.Beta = infoNative.Beta;
            infoManaged.K = infoNative.K;
            infoManaged.P = infoNative.P;
            infoManaged.Momentum = infoNative.Momentum;
            infoManaged.Eps = infoNative.Eps;            
            infoManaged.FactorH = infoNative.fH;
            infoManaged.FactorW = infoNative.fW;
            infoManaged.HasBias = infoNative.HasBias;
            infoManaged.Scaling = infoManaged.IsNormLayer ? infoNative.Scaling : false;
            infoManaged.AcrossChannels = infoNative.AcrossChannels;
            infoManaged.LockUpdate = infoNative.Lockable ? (bool?)infoNative.Locked : (bool?)false;
            infoManaged.Lockable = infoNative.Lockable;

            infoManaged.InputsNames = new System.Collections.Generic.List<string>();
            foreach (var index in infoManaged.Inputs)
            {
                var infoNativ = new LayerInfo();
                DNNGetLayerInfo(index, ref infoNativ);
                infoManaged.InputsNames.Add(infoNativ.Name);
            }

            return ref infoManaged;
        }

        public void ApplyParameters()
        {
            var info = new ModelInfo();
            DNNGetModelInfo(ref info);

            Name = new string(info.Name);
            Dataset = (DNNDatasets)info.Dataset;
            CostFunction = (DNNCosts)info.CostFunction;
            LayerCount = info.LayerCount;
            CostLayerCount = info.CostLayerCount;
            CostIndex = info.CostIndex;
            GroupIndex = info.GroupIndex;
            LabelIndex = info.LabelIndex;
            Hierarchies = info.Hierarchies;
            TrainingSamples = info.TrainSamplesCount;
            TestingSamples = info.TestSamplesCount;
            MeanStdNormalization = info.MeanStdNormalization;
            DisableLocking = info.DisableLocking;
            DNNDisableLocking(DisableLocking);

            LabelsCollection = new string[Hierarchies][];

            switch (Dataset)
            {
                case DNNDatasets.tinyimagenet:
                    LabelsCollection[0] = GetTextLabels(Path.Combine(DatasetsDirectory, Dataset.ToString(), "classnames.txt"));
                    /*LabelsCollection[0] = new string[200];
                    for (int i = 0; i < 200; i++)
                        LabelsCollection[0][i] = i.ToString();*/
                    if (info.MeanTrainSet.Length >= 3)
                    {
                        for (int i = 0; i < 3; i++)
                        {
                            MeanTrainSet[i] = info.MeanTrainSet[i];
                            StdTrainSet[i] = info.StdTrainSet[i];
                        }
                    }
                    break;

                case DNNDatasets.cifar10:
                    LabelsCollection[0] = GetTextLabels(Path.Combine(DatasetsDirectory, Dataset.ToString(), "batches.meta.txt"));
                    if (info.MeanTrainSet.Length >= 3)
                    {
                        for (int i = 0; i < 3; i++)
                        {
                            MeanTrainSet[i] = info.MeanTrainSet[i];
                            StdTrainSet[i] = info.StdTrainSet[i];
                        }
                    }
                    break;

                case DNNDatasets.cifar100:
                    LabelsCollection[0] = GetTextLabels(Path.Combine(DatasetsDirectory, Dataset.ToString(), "coarse_label_names.txt"));
                    LabelsCollection[1] = GetTextLabels(Path.Combine(DatasetsDirectory, Dataset.ToString(), "fine_label_names.txt"));
                    if (info.MeanTrainSet.Length >= 3)
                    {
                        for (int i = 0; i < 3; i++)
                        {
                            MeanTrainSet[i] = info.MeanTrainSet[i];
                            StdTrainSet[i] = info.StdTrainSet[i];
                        }
                    }
                    break;

                case DNNDatasets.fashionmnist:
                    LabelsCollection[0] = GetTextLabels(Path.Combine(DatasetsDirectory, Dataset.ToString(), "batches.meta.txt"));
                    if (info.MeanTrainSet.Length >= 1)
                    {
                        for (int i = 0; i < 1; i++)
                        {
                            MeanTrainSet[i] = info.MeanTrainSet[i];
                            StdTrainSet[i] = info.StdTrainSet[i];
                        }
                    }
                    break;

                case DNNDatasets.mnist:
                    LabelsCollection[0] = new string[10];
                    for (int i = 0; i < 10; i++)
                        LabelsCollection[0][i] = i.ToString();
                    if (info.MeanTrainSet.Length >= 1)
                    {
                        for (int i = 0; i < 1; i++)
                        {
                            MeanTrainSet[i] = info.MeanTrainSet[i];
                            StdTrainSet[i] = info.StdTrainSet[i];
                        }
                    }
                    break;
            }

            Layers = new System.Collections.ObjectModel.ObservableCollection<DNNLayerInfo>();
            TrainingStrategies = new System.Collections.ObjectModel.ObservableCollection<DNNTrainingStrategy>();
            CostLayers = new DNNCostLayer[CostLayerCount];

            UInt64 counter = 0;
            for (UInt64 layer = 0; layer < LayerCount; layer++)
            {
                DNNLayerInfo? inf = null;
                inf = GetLayerInfo(ref inf, layer);
                if (inf != null)
                {
                    Layers.Add(inf);

                    if (Layers[(int)layer].LayerType == DNNLayerTypes.Cost)
                        CostLayers[counter++] = new DNNCostLayer(Layers[(int)layer].Cost, Layers[(int)layer].LayerIndex, Layers[(int)layer].GroupIndex, Layers[(int)layer].LabelIndex, Layers[(int)layer].NeuronCount, Layers[(int)layer].Name, Layers[(int)layer].Weight);
                }
            }

            if (CostLayers.Length > 0 && CostIndex < (UInt64)CostLayers.Length)
            {
                GroupIndex = CostLayers[CostIndex].GroupIndex;
                LabelIndex = CostLayers[CostIndex].LabelIndex;
                ClassCount = CostLayers[CostIndex].ClassCount;
            }

            Optimizer = (DNNOptimizers)GetOptimizer();
        }

        public DNNModel(string definition)
        {
            Duration = new System.Diagnostics.Stopwatch();
            sb = new System.Text.StringBuilder();
            State = DNNStates.Idle;
            OldState = DNNStates.Idle;
            TaskState = DNNTaskStates.Stopped;
            MeanTrainSet = new Float[] { (Float)0, (Float)0, (Float)0 };
            StdTrainSet = new Float[] { (Float)0, (Float)0, (Float)0 };
            StorageDirectory = Path.Combine(Environment.GetFolderPath(RuntimeInformation.IsOSPlatform(OSPlatform.Windows) ? Environment.SpecialFolder.MyDocuments : Environment.SpecialFolder.UserProfile), "convnet");
            DatasetsDirectory = Path.Combine(StorageDirectory, "datasets");
            DefinitionsDirectory = Path.Combine(StorageDirectory, "definitions");

            GroupIndex = 0;
            LabelIndex = 0;
            CostIndex = 0;
            Multiplier = 1;

            DNNDataprovider(StorageDirectory);

            CheckMsg checkMsg = new CheckMsg();
            if (DNNRead(definition, ref checkMsg) == 1)
            {
                DNNLoadDataset();
                Definition = definition;
                ApplyParameters();

                WorkerTimer = new System.Timers.Timer(1000.0);
                WorkerTimer.Elapsed += new System.Timers.ElapsedEventHandler(OnElapsed);
            }
            else
            {
                throw new Exception(checkMsg.Message);
            }
        }

        public void SetPersistOptimizer(bool persist)
        {
            DNNPersistOptimizer(persist);
            PersistOptimizer = persist;
        }

        public void SetDisableLocking(bool disable)
        {
            DNNDisableLocking(disable);
            DisableLocking = disable;
        }

        public void GetConfusionMatrix()
        {
            if (CostLayers != null && CostIndex < (UInt64)CostLayers.Length)
            {
                var classCount = CostLayers[CostIndex].ClassCount;
                ConfusionMatrix = new UInt64[classCount * classCount];
                DNNGetConfusionMatrix(CostIndex, ConfusionMatrix);
            }
        }

        public bool SetShuffleCount(UInt64 count)
        {
            return DNNSetShuffleCount(count);
        }

        public bool BatchNormUsed()
        {
            return DNNBatchNormUsed();
        }

        public static bool StochasticEnabled()
        {
            return DNNStochasticEnabled();
        }

        public void UpdateLayerStatistics(ref DNNLayerInfo? info, UInt64 layerIndex, bool updateUI)
        {
            if (info != null)
            {
                var statsInfo = new StatsInfo();
                DNNRefreshStatistics(layerIndex, ref statsInfo);

                info.Description = statsInfo.Description;
                info.NeuronsStats = new DNNStats(ref statsInfo.NeuronsStats);
                info.WeightsStats = new DNNStats(ref statsInfo.WeightsStats);
                info.BiasesStats = new DNNStats(ref statsInfo.BiasesStats);
                info.FPropLayerTime = statsInfo.FPropLayerTime;
                info.BPropLayerTime = statsInfo.BPropLayerTime;
                info.UpdateLayerTime = statsInfo.UpdateLayerTime;
                fpropTime = statsInfo.FPropTime;
                bpropTime = statsInfo.BPropTime;
                updateTime = statsInfo.UpdateTime;
                info.LockUpdate = info.Lockable ? (bool?)statsInfo.Locked : (bool?)false;

                if (updateUI)
                {
                    switch (info.LayerType)
                    {
                        case DNNLayerTypes.Input:
                            {
                                var channels = info.C;
                                var color = channels == 3;
                                var width = info.W;
                                var height = info.H;
                                var area = width * height;
                                var nativeTotalSize = color ? 3 * area : area + width;
                                var totalSize = 4 * area;
                                var format = Avalonia.Platform.PixelFormat.Rgba8888;
                                var stride = (int)width * ((format.BitsPerPixel + 7) / 8);
                                var snapshot = new Float[nativeTotalSize];
                                var labelVector = new UInt64[Hierarchies];
                                
                                if (totalSize > 0 && totalSize <= int.MaxValue)
                                {
                                    var pictureLoaded = DNNGetInputSnapShot(snapshot, labelVector);

                                    if (pictureLoaded && LabelsCollection != null)
                                    {
                                        var img = new Byte[nativeTotalSize];
                                        if (MeanStdNormalization)
                                            for (UInt64 channel = 0; channel < channels; channel++)
                                                for (UInt64 hw = 0; hw < area; hw++)
                                                    img[(hw * channels) + channel] = pictureLoaded ? FloatSaturate((snapshot[hw + channel * area] * StdTrainSet[channel]) + MeanTrainSet[channel]) : FloatSaturate(MeanTrainSet[channel]);
                                        else
                                            for (UInt64 channel = 0; channel < channels; channel++)
                                                for (UInt64 hw = 0; hw < area; hw++)
                                                    img[(hw * channels) + channel] = pictureLoaded ? FloatSaturate((snapshot[hw + channel * area] + (Float)(2)) * 64) : FloatSaturate(128);

                                        var newImg = new Byte[totalSize];
                                        if (color)
                                        {
                                            for (var i = 0ul; i < area; i++)
                                            {
                                                newImg[(i * 4) + 0] = img[(i * 3) + 0];  // R
                                                newImg[(i * 4) + 1] = img[(i * 3) + 1];  // G
                                                newImg[(i * 4) + 2] = img[(i * 3) + 2];  // B
                                                newImg[(i * 4) + 3] = 255;               // A
                                            }
                                        }
                                        else
                                        {
                                            for (var i = 0ul; i < area; i++)
                                            {
                                                newImg[(i * 4) + 0] = img[i];  // R
                                                newImg[(i * 4) + 1] = img[i];  // G
                                                newImg[(i * 4) + 2] = img[i];  // B
                                                newImg[(i * 4) + 3] = 255;     // A
                                            }
                                        }

                                        var length = Marshal.SizeOf(newImg[0]) * newImg.Length;
                                        IntPtr pnt = Marshal.AllocHGlobal(length);
                                        Marshal.Copy(newImg, 0, pnt, newImg.Length);
                                        var bitmap = new WriteableBitmap(format, AlphaFormat.Premul, pnt, new PixelSize((int)width, (int)height), new Vector(96, 96), stride);
                                        Marshal.FreeHGlobal(pnt);
                                        InputSnapshot = bitmap;
                                        Label = LabelsCollection[LabelIndex][labelVector[LabelIndex]];
                                    }
                                    else
                                        Label = System.String.Empty;
                                }
                            }
                            break;

                        case DNNLayerTypes.Convolution:
                        case DNNLayerTypes.ConvolutionTranspose:
                        case DNNLayerTypes.DepthwiseConvolution:
                            {
                                var depthwise = info.LayerType == DNNLayerTypes.DepthwiseConvolution;
                                var grouped = !depthwise && info.Groups > 1;
                                var color = !depthwise && !grouped && info.InputC == 3;
                                var border = (grouped || color || info.KernelH != 1 || info.KernelW != 1) ? (UInt64)1 : (UInt64)0;
                                var pitchH = info.KernelH + border;
                                var pitchW = info.KernelW + border;
                                var width = info.C * pitchH + border;
                                var height = color ? (pitchW + 3 * border) : (depthwise ? (pitchW + border) : ((info.InputC / info.Groups) * pitchW + border));
                                var area = height * width;
                                var nativeTotalSize = color ? 3 * area : area + width;
                                var totalSize = 4 * area;
                                var format = Avalonia.Platform.PixelFormat.Rgba8888;
                                var stride = (int)width * ((format.BitsPerPixel + 7) / 8);

                                if (totalSize > 0 && totalSize <= int.MaxValue)
                                {
                                    var img = new Byte[nativeTotalSize];
                                    DNNGetImage(layerIndex, BackgroundColor, img);
                                    
                                    var newImg = new Byte[totalSize];
                                    if (color)
                                    {
                                        for (var i = 0ul; i < area; i++)
                                        {
                                            newImg[(i * 4) + 0] = img[(i * 3) + 0];  // R
                                            newImg[(i * 4) + 1] = img[(i * 3) + 1];  // G
                                            newImg[(i * 4) + 2] = img[(i * 3) + 2];  // B
                                            newImg[(i * 4) + 3] = 255;               // A
                                        }
                                    }
                                    else
                                    {
                                        for (var i = 0ul; i < area; i++)
                                        {
                                            newImg[(i * 4) + 0] = img[i];  // R
                                            newImg[(i * 4) + 1] = img[i];  // G
                                            newImg[(i * 4) + 2] = img[i];  // B
                                            newImg[(i * 4) + 3] = 255;     // A
                                        }
                                    }
                                    
                                    var length = Marshal.SizeOf(newImg[0]) * newImg.Length;
                                    IntPtr pnt = Marshal.AllocHGlobal(length);
                                    Marshal.Copy(newImg, 0, pnt, newImg.Length);
                                    var bitmap = new WriteableBitmap(format, AlphaFormat.Premul, pnt, new PixelSize((int)width, (int)height), new Vector(96, 96), stride);
                                    Marshal.FreeHGlobal(pnt);
                                    info.WeightsSnapshotX = (int)(width * BlockSize);
                                    info.WeightsSnapshotY = (int)(height * BlockSize);
                                    info.WeightsSnapshot = bitmap;
                                }
                            }
                            break;

                        case DNNLayerTypes.Dense:
                            {
                                var width = info.C;
                                var height = info.InputC;
                                var area = height * width;
                                var nativeTotalSize = area + width;
                                var totalSize = 4 * area;
                                var format = Avalonia.Platform.PixelFormat.Rgba8888;
                                var stride = (int)width * ((format.BitsPerPixel + 7) / 8);

                                if (totalSize > 0 && totalSize <= int.MaxValue)
                                {
                                    var img = new Byte[nativeTotalSize];
                                    DNNGetImage(layerIndex, BackgroundColor, img);
                                    
                                    var newImg = new Byte[totalSize];
                                    for (var i = 0ul; i < area; i++)
                                    {
                                        newImg[(i * 4) + 0] = img[i];  // R
                                        newImg[(i * 4) + 1] = img[i];  // G
                                        newImg[(i * 4) + 2] = img[i];  // B
                                        newImg[(i * 4) + 3] = 255;     // A
                                    }

                                    var length = Marshal.SizeOf(newImg[0]) * newImg.Length;
                                    IntPtr pnt = Marshal.AllocHGlobal(length);
                                    Marshal.Copy(newImg, 0, pnt, newImg.Length);
                                    var bitmap = new WriteableBitmap(format, AlphaFormat.Premul, pnt, new PixelSize((int)width, (int)height), new Vector(96, 96), stride);
                                    Marshal.FreeHGlobal(pnt);
                                    info.WeightsSnapshotX = (int)(width * BlockSize);
                                    info.WeightsSnapshotY = (int)(height * BlockSize);
                                    info.WeightsSnapshot = bitmap;
                                }
                            }
                        break;

                        case DNNLayerTypes.BatchNorm:
                        case DNNLayerTypes.BatchNormActivation:
                        case DNNLayerTypes.BatchNormActivationDropout:
                        case DNNLayerTypes.BatchNormRelu:
                        case DNNLayerTypes.GroupNorm:
                        case DNNLayerTypes.LayerNorm:
                            {
                                if (info.BiasCount > 0)
                                {
                                    var width = info.BiasCount;
                                    var height = (info.WeightCount / width) + 3;
                                    var area = width * height;
                                    var nativeTotalSize = area + width;
                                    var totalSize = 4 * area;
                                    var format = Avalonia.Platform.PixelFormat.Rgba8888;
                                    var stride = (int)width * ((format.BitsPerPixel + 7) / 8);

                                    if (totalSize > 0 && totalSize <= int.MaxValue)
                                    {
                                        var img = new Byte[(int)(nativeTotalSize)];
                                        DNNGetImage(info.LayerIndex, BackgroundColor, img);

                                        var newImg = new Byte[totalSize];
                                        for (var i = 0ul; i < area; i++)
                                        {
                                            newImg[(i * 4) + 0] = img[i];  // R
                                            newImg[(i * 4) + 1] = img[i];  // G
                                            newImg[(i * 4) + 2] = img[i];  // B
                                            newImg[(i * 4) + 3] = 255;     // A
                                        }
                                        
                                        var length = Marshal.SizeOf(newImg[0]) * newImg.Length;
                                        IntPtr pnt = Marshal.AllocHGlobal(length);
                                        Marshal.Copy(newImg, 0, pnt, newImg.Length);
                                        var bitmap = new WriteableBitmap(format, AlphaFormat.Premul, pnt, new PixelSize((int)width, (int)height), new Vector(96, 96), stride);
                                        Marshal.FreeHGlobal(pnt);
                                        info.WeightsSnapshotX = (int)(width * BlockSize);
                                        info.WeightsSnapshotY = (int)(height * BlockSize);
                                        info.WeightsSnapshot = bitmap;
                                    }
                                }
                            }
                            break;

                        case DNNLayerTypes.PRelu:
                            {
                                var width = info.WeightCount;
                                var height = (UInt64)4;
                                var area = width * height;
                                var nativeTotalSize = area;
                                var totalSize = 4 * area;
                                var format = Avalonia.Platform.PixelFormat.Rgba8888;
                                var stride = (int)width * ((format.BitsPerPixel + 7) / 8);

                                if (totalSize > 0 && totalSize <= int.MaxValue)
                                {
                                    var img = new Byte[(int)(nativeTotalSize)];
                                    DNNGetImage(info.LayerIndex, BackgroundColor, img);

                                    var newImg = new Byte[totalSize];
                                    for (var i = 0ul; i < area; i++)
                                    {
                                        newImg[(i * 4) + 0] = img[i];  // R
                                        newImg[(i * 4) + 1] = img[i];  // G
                                        newImg[(i * 4) + 2] = img[i];  // B
                                        newImg[(i * 4) + 3] = 255;     // A
                                    }

                                    var length = Marshal.SizeOf(newImg[0]) * newImg.Length;
                                    IntPtr pnt = Marshal.AllocHGlobal(length);
                                    Marshal.Copy(newImg, 0, pnt, newImg.Length);
                                    var bitmap = new WriteableBitmap(format, AlphaFormat.Premul, pnt, new PixelSize((int)width, (int)height), new Vector(96, 96), stride);
                                    Marshal.FreeHGlobal(pnt);
                                    info.WeightsSnapshotX = (int)(width * BlockSize);
                                    info.WeightsSnapshotY = (int)(height * BlockSize);
                                    info.WeightsSnapshot = bitmap;
                                }
                            }
                            break;
                    }
                }
            }
        }

        public void UpdateLayerInfo(UInt64 layerIndex, bool updateUI)
        {
            if (Layers != null && layerIndex < (UInt64)Layers.Count)
            {
                var layer = Layers[(int)layerIndex];

                if (layerIndex == 0)
                    GetLayerInfo(ref layer, layerIndex);

                UpdateLayerStatistics(ref layer, layerIndex, updateUI);
            }
        }

        public bool SetFormat(bool plain)
        {
            var ret = DNNSetFormat(plain);

            if (ret)
                PlainFormat = plain;

            return ret;
        }

        public void SetOptimizer(DNNOptimizers strategy)
        {
            if (strategy != Optimizer)
            {
                DNNSetOptimizer((Optimizers)strategy);
                Optimizer = strategy;
            }
        }

        public void ResetOptimizer()
        {
            DNNResetOptimizer();
        }

        public void SetUseTrainingStrategy(bool enable)
        {
            DNNSetUseTrainingStrategy(enable);
            UseTrainingStrategy = enable;
        }

        public void SetCostIndex(UInt64 index)
        {
            if (CostLayers != null && index < (UInt64)CostLayers.Length)
            {
                DNNSetCostIndex(index);
                CostIndex = index;

                GroupIndex = CostLayers[CostIndex].GroupIndex;
                LabelIndex = CostLayers[CostIndex].LabelIndex;
                ClassCount = CostLayers[CostIndex].ClassCount;
            }
        }

        public void UpdateCostInfo(UInt64 index)
        {
            var info = new CostInfo();
            DNNGetCostInfo(index, ref info);

            if (CostLayers != null && index < (UInt64)CostLayers.Length)
            {
                CostLayers[index].TrainErrors = info.TrainErrors;
                CostLayers[index].TrainLoss = info.TrainLoss;
                CostLayers[index].AvgTrainLoss = info.AvgTrainLoss;
                CostLayers[index].TrainErrorPercentage = info.TrainErrorPercentage;
                CostLayers[index].TrainAccuracy = (Float)100 - info.TrainErrorPercentage;

                CostLayers[index].TestErrors = info.TestErrors;
                CostLayers[index].TestLoss = info.TestLoss;
                CostLayers[index].AvgTestLoss = info.AvgTestLoss;
                CostLayers[index].TestErrorPercentage = info.TestErrorPercentage;
                CostLayers[index].TestAccuracy = (Float)100 - info.TestErrorPercentage;
            }
        }

        public void AddTrainingRate(DNNTrainingRate rate, bool clear, UInt64 gotoEpoch, UInt64 trainSamples)
        {
            var nativeRate = new TrainingRate((Optimizers)rate.Optimizer, rate.Momentum, rate.Beta2, rate.L2Penalty, rate.Dropout, rate.Eps, rate.N, rate.D, rate.H, rate.W, rate.PadD, rate.PadH, rate.PadW, rate.Cycles, rate.Epochs, rate.EpochMultiplier, rate.MaximumRate, rate.MinimumRate, rate.FinalRate, rate.Gamma, rate.DecayAfterEpochs, rate.DecayFactor, rate.HorizontalFlip, rate.VerticalFlip, rate.InputDropout, rate.Cutout, rate.CutMix, rate.AutoAugment, rate.ColorCast, rate.ColorAngle, rate.Distortion, (Interpolations)rate.Interpolation, rate.Scaling, rate.Rotation);

            DNNAddTrainingRate(ref nativeRate, clear, gotoEpoch, trainSamples);
        }

        public void AddTrainingRateSGDR(DNNTrainingRate rate, bool clear, UInt64 gotoEpoch, UInt64 gotoCycle, UInt64 trainSamples)
        {
            var nativeRate = new TrainingRate((Optimizers)rate.Optimizer, rate.Momentum, rate.Beta2, rate.L2Penalty, rate.Dropout, rate.Eps, rate.N, rate.D, rate.H, rate.W, rate.PadD, rate.PadH, rate.PadW, rate.Cycles, rate.Epochs, rate.EpochMultiplier, rate.MaximumRate, rate.MinimumRate, rate.FinalRate, rate.Gamma, rate.DecayAfterEpochs, rate.DecayFactor, rate.HorizontalFlip, rate.VerticalFlip, rate.InputDropout, rate.Cutout, rate.CutMix, rate.AutoAugment, rate.ColorCast, rate.ColorAngle, rate.Distortion, (Interpolations)rate.Interpolation, rate.Scaling, rate.Rotation);

            DNNAddTrainingRateSGDR(ref nativeRate, clear, gotoEpoch, gotoCycle, trainSamples);
        }

        public void ClearTrainingStrategies()
        {
            DNNClearTrainingStrategies();
        }

        public void AddTrainingStrategy(DNNTrainingStrategy strategy)
        {
            var nativeStrategy = new TrainingStrategy(strategy.Epochs, strategy.N, strategy.D, strategy.H, strategy.W, strategy.PadD, strategy.PadH, strategy.PadW, strategy.Momentum, strategy.Beta2, strategy.Gamma, strategy.L2Penalty, strategy.Dropout, strategy.HorizontalFlip, strategy.VerticalFlip, strategy.InputDropout, strategy.Cutout, strategy.CutMix, strategy.AutoAugment, strategy.ColorCast, strategy.ColorAngle, strategy.Distortion, (Interpolations)strategy.Interpolation, strategy.Scaling, strategy.Rotation);

            DNNAddTrainingStrategy(ref nativeStrategy);
        }

        public void Start(bool training)
        {
            unsafe
            {
                if (NewEpoch != null)
                    DNNSetNewEpochDelegate(Marshal.GetFunctionPointerForDelegate(NewEpoch).ToPointer());
                else
                    DNNSetNewEpochDelegate(null);
            }

            SampleRate = (Float)0;
            State = DNNStates.Idle;
            IsTraining = training;
            if (IsTraining)
                DNNTraining();
            else
                DNNTesting();

            TaskState = DNNTaskStates.Running;
            WorkerTimer.Start();
            Duration.Start();
        }

        public void Stop()
        {
            SampleRate = (Float)0;
            Duration.Reset();
            DNNStop();
            WorkerTimer.Stop();
            State = DNNStates.Completed;
            TaskState = DNNTaskStates.Stopped;
        }

        public void Pause()
        {
            WorkerTimer.Stop();
            Duration.Stop();
            DNNPause();
            TaskState = DNNTaskStates.Paused;
        }

        public void Resume()
        {
            DNNResume();
            Duration.Start();
            WorkerTimer.Start();
            TaskState = DNNTaskStates.Running;
        }

        public void SetLocked(bool locked)
        {
            if (Layers == null || LayerCount == 0)
                return;

            DNNSetLocked(locked);

            for (var i = (UInt64)0; i < LayerCount; i++)
                if (Layers[(int)i].Lockable)
                    Layers[(int)i].LockUpdate = locked;
                
            for (var i = LayerCount - 1; i > 0; i--)
                if (Layers[(int)i].Lockable)
                {
                    Layers[(int)i].LockUpdate = false;
                    return;
                }            
        }

        public void SetLayerLocked(UInt64 layerIndex, bool locked)
        {
            DNNSetLayerLocked(layerIndex, locked);
        }

        public DNNCheckMsg Check(ref StringBuilder definition)
        {
            // NormalizeDefinition can grow the definition (for example, each
            // '[' is prefixed with a newline and CRLF uses two characters).
            var requiredCapacity = definition.Length * 3L + 16L;
            if (requiredCapacity > int.MaxValue)
                requiredCapacity = int.MaxValue;
            definition.EnsureCapacity((int)requiredCapacity);

            var checkMsg = new CheckMsg();

            DNNCheck(definition, ref checkMsg);

            return new DNNCheckMsg(checkMsg.Row, checkMsg.Column, checkMsg.Message, checkMsg.Error, definition.ToString());
        }
            
        public int Load(string fileName)
        {
            var checkMsg = new CheckMsg();

            DNNModelDispose();
            DNNDataprovider(StorageDirectory);

            GC.Collect(GC.MaxGeneration, GCCollectionMode.Forced, true, true);

            if (DNNLoad(fileName, ref checkMsg) == 1)
            {
                DNNLoadDataset();

                var reader = new System.IO.StreamReader(fileName, true);
                Definition = reader.ReadToEnd();
                reader.Close();

                DNNResetWeights();
                ApplyParameters();
            }
            else
                throw new Exception(checkMsg.Message);

            GC.Collect(GC.MaxGeneration, GCCollectionMode.Forced, true, true);

            return 1;
        }

        public bool LoadDataset()
        {
            return DNNLoadDataset();
        }

        public bool LoadModel(string fileName)
        {
            return DNNLoadModel(fileName);
        }

        public bool SaveModel(string fileName)
        {
            return DNNSaveModel(fileName);
        }

        public bool ClearLog()
        {
            return DNNClearLog();
        }

        public bool LoadLog(string fileName)
        {
            return DNNLoadLog(fileName);
        }

        public bool SaveLog(string fileName)
        {
            return DNNSaveLog(fileName);
        }

        public int LoadWeights(string fileName, bool persist, bool skipCheck = false)
        {
            var ret = DNNLoadWeights(fileName, persist, skipCheck);

            Optimizer = (DNNOptimizers)GetOptimizer();

            if (ret == 0 && SelectedIndex > 0 && Layers != null && SelectedIndex < Layers.Count)
            {
                var layerInfo = Layers[SelectedIndex];
                UpdateLayerStatistics(ref layerInfo, (UInt64)SelectedIndex, true);
            }

            return ret;
        }

        public int SaveWeights(string fileName, bool persist)
        {
            return DNNSaveWeights(fileName, persist);
        }

        public void ResetWeights()
        {
            DNNResetWeights();
        }

        public int LoadLayerWeights(string fileName, UInt64 layerIndex)
        {
            var ret = DNNLoadLayerWeights(fileName, layerIndex, false);

            if (ret == 0 && Layers != null && layerIndex < (UInt64)Layers.Count)
            {
                var layerInfo = Layers[(int)layerIndex];
                UpdateLayerStatistics(ref layerInfo, layerIndex, layerIndex == (UInt64)SelectedIndex);
            }

            return ret;
        }

        public int SaveLayerWeights(string fileName, UInt64 layerIndex)
        {
            return DNNSaveLayerWeights(fileName, layerIndex, false);
        }

        public void ResetLayerWeights(UInt64 layerIndex)
        {
            DNNResetLayerWeights(layerIndex);
        }

        protected virtual void Dispose(bool disposing)
        {
            if (!disposedValue)
            {
                if (disposing)
                {
                    // TODO: dispose managed state (managed objects)
                    WorkerTimer.Close();
                }

                DNNModelDispose();
                DNNDataproviderDispose();
                // TODO: free unmanaged resources (unmanaged objects) and override finalizer
                // TODO: set large fields to null
                disposedValue = true;
            }
        }

        // TODO: override finalizer only if 'Dispose(bool disposing)' has code to free unmanaged resources
        ~DNNModel()
        {
            // Do not change this code. Put cleanup code in 'Dispose(bool disposing)' method
            Dispose(disposing: false);
        }

        public void Dispose()
        {
            // Do not change this code. Put cleanup code in 'Dispose(bool disposing)' method
            Dispose(disposing: true);
            GC.SuppressFinalize(this);
        }
    };
}
