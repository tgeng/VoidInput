import { VoidInputController } from './controller';
import { isInsideGoogleDocsEventIframe } from './google-docs-adapter';

declare global {
  interface Window {
    __VOIDINPUT_CONTROLLER__?: VoidInputController;
  }
}

function bootstrap(): void {
  if (
    typeof window === 'undefined' ||
    window.__VOIDINPUT_CONTROLLER__ ||
    isInsideGoogleDocsEventIframe(window)
  ) {
    return;
  }

  const lexiconUrl =
    typeof chrome !== 'undefined' && chrome.runtime?.getURL
      ? chrome.runtime.getURL('data/lexicon.json')
      : undefined;

  const controller = new VoidInputController({
    doc: document,
    lexiconUrl,
  });

  window.__VOIDINPUT_CONTROLLER__ = controller;
  void controller.init();
}

bootstrap();
