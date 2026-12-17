import { docsLlmsFull } from '@/lib/source';

export const revalidate = false;

export async function GET() {
  return (await docsLlmsFull.serve('/llms-full.txt'))!;
}
