import { useCallback, useEffect, useRef, useState } from 'react';
import { ChatPlayground } from './components/ChatPlayground';
import { ExplainerSection } from './components/ExplainerSection';
import { Header } from './components/Header';
import { SampleOutputs } from './components/SampleOutputs';
import { TrainingLab } from './components/TrainingLab';
import { BUNDLED_CORPORA } from './data/corpora';
import { getArchitectureSpec } from './ml/models';
import { extractDefaultSeed, validateCorpus } from './ml/tokenizer';
import {
  TrainingCancelledError,
  TrainingValidationError,
  trainLanguageModel,
} from './ml/trainer';
import type {
  DatasetId,
  LossPoint,
  ModelArchitecture,
  ModelSize,
  TrainedModelBundle,
  TrainingStatus,
} from './ml/types';

export default function App() {
  // Training Lab configuration state
  const [datasetId, setDatasetId] = useState<DatasetId>('shakespeare');
  const [customText, setCustomText] = useState<string>('');
  const [architecture, setArchitecture] = useState<ModelArchitecture>('transformer');
  const [modelSize, setModelSize] = useState<ModelSize>('small');

  // Training lifecycle state
  const [status, setStatus] = useState<TrainingStatus>('not-trained');
  const [playfulMessage, setPlayfulMessage] = useState<string>(
    'Choose a dataset and architecture, then press Train Model to start real in-browser learning.'
  );
  const [errorMessage, setErrorMessage] = useState<string | null>(null);
  const [currentEpoch, setCurrentEpoch] = useState<number>(0);
  const [totalEpochs, setTotalEpochs] = useState<number>(10);
  const [currentStep, setCurrentStep] = useState<number>(0);
  const [totalSteps, setTotalSteps] = useState<number>(160);
  const [lossHistory, setLossHistory] = useState<LossPoint[]>([]);

  // Active trained model (retained across cancelled/failed retraining if one already exists)
  const [activeModel, setActiveModel] = useState<TrainedModelBundle | null>(null);
  const [retainedPreviousModelNotice, setRetainedPreviousModelNotice] = useState<string | null>(
    null
  );

  // Shared generation settings between Chat Playground & Sample Outputs
  const [temperature, setTemperature] = useState<number>(0.8);
  const [maxLength, setMaxLength] = useState<number>(120);
  const [seedText, setSeedText] = useState<string>(BUNDLED_CORPORA.shakespeare.suggestedSeed);

  // Refs to prevent duplicate training loops and dispose weights safely on unmount
  const trainingAbortRef = useRef<AbortController | null>(null);
  const trainingRunIdRef = useRef<number>(0);
  const activeModelRef = useRef<TrainedModelBundle | null>(null);

  useEffect(() => {
    activeModelRef.current = activeModel;
  }, [activeModel]);

  useEffect(() => {
    return () => {
      trainingAbortRef.current?.abort();
      activeModelRef.current?.model.dispose();
    };
  }, []);

  // Keep totalEpochs/totalSteps synced with selected architecture/size when idle
  useEffect(() => {
    if (status === 'not-trained' || status === 'invalid-input') {
      const spec = getArchitectureSpec(architecture, modelSize);
      setTotalEpochs(spec.epochs);
      setTotalSteps(spec.epochs * spec.stepsPerEpoch);
    }
  }, [architecture, modelSize, status]);

  const handleDatasetChange = useCallback((nextId: DatasetId) => {
    setDatasetId(nextId);
    setErrorMessage(null);
    if (status === 'invalid-input') {
      setStatus('not-trained');
      setPlayfulMessage('Dataset updated. Ready to train when you are.');
    }
  }, [status]);

  const handleCustomTextChange = useCallback((nextText: string) => {
    setCustomText(nextText);
    setErrorMessage(null);
    if (status === 'invalid-input') {
      setStatus('not-trained');
    }
  }, [status]);

  const handleStartTraining = useCallback(async () => {
    // Prevent duplicate training loops
    if (trainingAbortRef.current) {
      return;
    }

    const spec = getArchitectureSpec(architecture, modelSize);
    const corpusText =
      datasetId === 'custom' ? customText : BUNDLED_CORPORA[datasetId].text;
    const datasetLabel =
      datasetId === 'custom' ? 'Custom Text' : BUNDLED_CORPORA[datasetId].name;
    const suggestedSeed =
      datasetId === 'custom'
        ? extractDefaultSeed(corpusText)
        : BUNDLED_CORPORA[datasetId].suggestedSeed;

    const preCheck = validateCorpus(corpusText, spec.contextLength, datasetId === 'custom');
    if (!preCheck.valid) {
      setStatus('invalid-input');
      setErrorMessage(preCheck.errors[0] ?? 'Please fix the input text before training.');
      setPlayfulMessage('Fix the inline validation error above to begin training.');
      return;
    }

    const runId = ++trainingRunIdRef.current;
    const controller = new AbortController();
    trainingAbortRef.current = controller;

    setStatus('validating');
    setErrorMessage(null);
    setRetainedPreviousModelNotice(null);
    setCurrentEpoch(0);
    setCurrentStep(0);
    setTotalEpochs(spec.epochs);
    setTotalSteps(spec.epochs * spec.stepsPerEpoch);
    setLossHistory([]);
    setPlayfulMessage('Validating Unicode characters and preparing training batches...');

    try {
      const newBundle = await trainLanguageModel({
        corpusText,
        datasetId,
        datasetLabel,
        suggestedSeed,
        architecture,
        size: modelSize,
        signal: controller.signal,
        onStatusChange: (phase, message) => {
          if (trainingRunIdRef.current !== runId) return;
          setStatus(phase);
          setPlayfulMessage(message);
        },
        onProgress: (update) => {
          if (trainingRunIdRef.current !== runId) return;
          setCurrentEpoch(update.epoch);
          setTotalEpochs(update.totalEpochs);
          setCurrentStep(update.step);
          setTotalSteps(update.totalSteps);
          setPlayfulMessage(update.playfulMessage);
          setLossHistory((prev) => [...prev, update.point]);
        },
      });

      if (trainingRunIdRef.current !== runId) {
        newBundle.model.dispose();
        return;
      }

      // Safely dispose the previous trained model once the new one succeeds
      const previous = activeModelRef.current;
      setActiveModel(newBundle);
      if (previous) {
        previous.model.dispose();
      }

      setSeedText(newBundle.suggestedSeed);
      setStatus('completed');
      setRetainedPreviousModelNotice(null);
      setPlayfulMessage(
        `Done! Final moving-average loss reached ${newBundle.finalLoss.toFixed(3)}. Scroll down to chat or compare temperatures.`
      );
    } catch (err) {
      if (trainingRunIdRef.current !== runId) return;

      const prev = activeModelRef.current;
      const retainedLabel = prev
        ? `Previous trained model retained for Chat & Samples: ${prev.datasetLabel} · ${
            prev.model.architecture === 'transformer' ? 'Transformer' : 'RNN (GRU)'
          } (${prev.model.size}) · Final loss ${prev.finalLoss.toFixed(3)}.`
        : null;

      if (err instanceof TrainingCancelledError) {
        setStatus('cancelled');
        setErrorMessage(null);
        setPlayfulMessage(
          'Training cancelled and partial weights discarded — no half-trained model was saved.'
        );
        setRetainedPreviousModelNotice(retainedLabel);
      } else if (err instanceof TrainingValidationError) {
        setStatus('invalid-input');
        setErrorMessage(err.issues[0] ?? 'Invalid training text.');
        setPlayfulMessage('Fix the training text issue and try again.');
        setRetainedPreviousModelNotice(retainedLabel);
      } else {
        const message =
          err instanceof Error
            ? err.message
            : 'Unexpected error while training in the browser. Try Small model size or Retry.';
        setStatus('failed');
        setErrorMessage(message);
        setPlayfulMessage('Training stopped due to an error. You can adjust settings or retry.');
        setRetainedPreviousModelNotice(retainedLabel);
      }
    } finally {
      if (trainingAbortRef.current === controller) {
        trainingAbortRef.current = null;
      }
    }
  }, [architecture, modelSize, datasetId, customText]);

  const handleCancelTraining = useCallback(() => {
    trainingAbortRef.current?.abort();
  }, []);

  const handleReset = useCallback(() => {
    trainingRunIdRef.current += 1;
    trainingAbortRef.current?.abort();
    trainingAbortRef.current = null;

    if (activeModelRef.current) {
      activeModelRef.current.model.dispose();
      activeModelRef.current = null;
    }

    const spec = getArchitectureSpec(architecture, modelSize);
    setActiveModel(null);
    setStatus('not-trained');
    setErrorMessage(null);
    setRetainedPreviousModelNotice(null);
    setCurrentEpoch(0);
    setCurrentStep(0);
    setTotalEpochs(spec.epochs);
    setTotalSteps(spec.epochs * spec.stepsPerEpoch);
    setLossHistory([]);
    setPlayfulMessage(
      'Lab reset and tensor memory cleared. Choose a corpus and click Train Model to begin.'
    );
  }, [architecture, modelSize]);

  return (
    <div className="min-h-screen bg-[#0B0F17] text-slate-100 flex flex-col">
      <Header />

      <main className="mx-auto w-full max-w-6xl flex-1 px-4 sm:px-6">
        <TrainingLab
          datasetId={datasetId}
          onDatasetChange={handleDatasetChange}
          customText={customText}
          onCustomTextChange={handleCustomTextChange}
          architecture={architecture}
          onArchitectureChange={setArchitecture}
          modelSize={modelSize}
          onModelSizeChange={setModelSize}
          status={status}
          playfulMessage={playfulMessage}
          errorMessage={errorMessage}
          currentEpoch={currentEpoch}
          totalEpochs={totalEpochs}
          currentStep={currentStep}
          totalSteps={totalSteps}
          lossHistory={lossHistory}
          activeModel={activeModel}
          retainedPreviousModelNotice={retainedPreviousModelNotice}
          onStartTraining={() => void handleStartTraining()}
          onCancelTraining={handleCancelTraining}
          onReset={handleReset}
        />

        <ChatPlayground
          activeModel={activeModel}
          retainedPreviousModelNotice={retainedPreviousModelNotice}
          temperature={temperature}
          onTemperatureChange={setTemperature}
          maxLength={maxLength}
          onMaxLengthChange={setMaxLength}
          seedText={seedText}
          onSeedTextChange={setSeedText}
        />

        <ExplainerSection />

        <SampleOutputs
          activeModel={activeModel}
          seedText={seedText}
          onSeedTextChange={setSeedText}
          maxLength={maxLength}
        />
      </main>

      <footer className="mt-8 border-t border-slate-800/80 py-6">
        <div className="mx-auto flex max-w-6xl flex-col sm:flex-row items-center justify-between gap-2 px-4 sm:px-6 text-xs text-slate-500">
          <span>MiniMind Playground — 100% client-side character-level language model lab</span>
          <span>Runs locally with TensorFlow.js · No backend or external APIs</span>
        </div>
      </footer>
    </div>
  );
}
