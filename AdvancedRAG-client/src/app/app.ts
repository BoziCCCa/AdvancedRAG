import { Component, inject, signal, ViewChild, ElementRef, AfterViewChecked } from '@angular/core';
import { HttpClient } from '@angular/common/http';
import { FormsModule } from '@angular/forms';
import { CommonModule } from '@angular/common';

export type Technique = 'naive' | 'ragfusion' | 'hyde';
export type IndexName = 'quickstart-index' | 'raptor-index';

export interface Message {
  role: 'user' | 'bot';
  text: string;
  loading?: boolean;
  grade?: string | null;
  game?: string | null;
  numDocs?: number;
}

interface ApiResponse {
  answer: string;
  grade?: string | null;
  game?: string | null;
  num_docs?: number;
}

@Component({
  selector: 'app-root',
  imports: [CommonModule, FormsModule],
  templateUrl: './app.html',
  styleUrl: './app.css'
})
export class App implements AfterViewChecked {
  private http = inject(HttpClient);

  @ViewChild('messagesEnd') messagesEnd!: ElementRef;

  messages = signal<Message[]>([]);
  inputText = '';
  isLoading = false;

  technique = signal<Technique>('ragfusion');
  useCrag = signal<boolean>(true);
  indexName = signal<IndexName>('quickstart-index');

  readonly techniques: { value: Technique; label: string; desc: string }[] = [
    { value: 'ragfusion', label: 'RAG Fusion', desc: 'Multi-query + RRF re-ranking' },
    { value: 'naive',     label: 'Naive',      desc: 'Single embedding lookup' },
    { value: 'hyde',      label: 'HyDE',       desc: 'Hypothetical doc retrieval' },
  ];

  readonly indexes: { value: IndexName; label: string; desc: string }[] = [
    { value: 'quickstart-index', label: 'Flat',   desc: 'Standard chunked index' },
    { value: 'raptor-index',     label: 'RAPTOR', desc: 'Hierarchical summary index' },
  ];

  ngAfterViewChecked() {
    try {
      this.messagesEnd.nativeElement.scrollIntoView({ behavior: 'smooth', block: 'end' });
    } catch {}
  }

  send() {
    const text = this.inputText.trim();
    if (!text || this.isLoading) return;

    this.inputText = '';
    this.isLoading = true;

    this.messages.update(msgs => [...msgs,
      { role: 'user', text },
      { role: 'bot', text: '', loading: true }
    ]);

    this.http.post<ApiResponse>('http://localhost:5000/ask-question', {
      question: text,
      technique: this.technique(),
      use_crag: this.useCrag(),
      index_name: this.indexName(),
    }).subscribe({
      next: (res) => {
        console.log('API response:', res);
        this.messages.update(msgs =>
          msgs.map((m, i) => i === msgs.length - 1 ? {
            role: 'bot',
            text: res.answer,
            loading: false,
            grade: res.grade ?? null,
            game: res.game ?? null,
            numDocs: res.num_docs ?? 0,
          } : m)
        );
        this.isLoading = false;
      },
      error: () => {
        this.messages.update(msgs =>
          msgs.map((m, i) => i === msgs.length - 1
            ? { role: 'bot', text: 'Error: could not reach the API.', loading: false }
            : m)
        );
        this.isLoading = false;
      }
    });
  }

  onKeydown(event: KeyboardEvent) {
    if (event.key === 'Enter' && !event.shiftKey) {
      event.preventDefault();
      this.send();
    }
  }

  gradeColor(grade: string | null | undefined): string {
    if (grade === 'correct')   return '#43b581';
    if (grade === 'ambiguous') return '#faa61a';
    if (grade === 'incorrect') return '#f04747';
    return '#7a8290';
  }
}
